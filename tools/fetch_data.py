"""Build data/solar_system.json and data/asteroids.json from NASA/JPL sources.

Development-time tool only: the simulator itself never touches the network.

Sources
  * Horizons API  - barycentric state vectors (DE441 + satellite ephemerides),
                    ecliptic J2000, geometric (no light-time/aberration), TDB.
  * NAIF kernels  - gm_de440.tpc (GM), pck00011.tpc (radii, poles, rotation).
  * SBDB Query    - osculating elements of real asteroids.
The remaining constants (J2, small-body mass estimates) are listed in
CATALOGUE below with their origin.
"""
import json
import math
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
EPOCH_JD = 2461406.5  # 2027-01-01 00:00 TDB
REFERENCE_DAYS = [10, 30, 365]
HORIZONS = "https://ssd.jpl.nasa.gov/api/horizons.api"
SBDB = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
NAIF = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/"

# name, kind, parent, NAIF id, Horizons command, overrides (km, km^3/s^2)
# J2 (and its reference radius): Mercury - Mazarico 2014; Venus - Konopliv 1999;
# Earth - EGM2008; Moon - GRAIL; Mars - MRO120; Jupiter - Durante 2020;
# Saturn - Iess 2019; Uranus/Neptune - Jacobson 2014/2009.
EST = "mass estimated from size and assumed density"
CATALOGUE = [
    ("Sun", "star", None, 10, "10", {}),
    ("Mercury", "planet", "Sun", 199, "199", {"j2": 5.03e-5}),
    ("Venus", "planet", "Sun", 299, "299", {"j2": 4.458e-6}),
    ("Earth", "planet", "Sun", 399, "399", {"j2": 1.08262668e-3}),
    ("Moon", "moon", "Earth", 301, "301", {"j2": 2.0321e-4}),
    ("Mars", "planet", "Sun", 499, "499", {"j2": 1.95545e-3, "j2_radius": 3396.0}),
    ("Phobos", "moon", "Mars", 401, "401", {}),
    ("Deimos", "moon", "Mars", 402, "402", {}),
    ("Jupiter", "planet", "Sun", 599, "599", {"j2": 1.4696572e-2}),
    ("Io", "moon", "Jupiter", 501, "501", {}),
    ("Europa", "moon", "Jupiter", 502, "502", {}),
    ("Ganymede", "moon", "Jupiter", 503, "503", {}),
    ("Callisto", "moon", "Jupiter", 504, "504", {}),
    ("Saturn", "planet", "Sun", 699, "699", {"j2": 1.629071e-2, "j2_radius": 60330.0}),
    ("Mimas", "moon", "Saturn", 601, "601", {}),
    ("Enceladus", "moon", "Saturn", 602, "602", {}),
    ("Tethys", "moon", "Saturn", 603, "603", {}),
    ("Dione", "moon", "Saturn", 604, "604", {}),
    ("Rhea", "moon", "Saturn", 605, "605", {}),
    ("Titan", "moon", "Saturn", 606, "606", {}),
    ("Iapetus", "moon", "Saturn", 608, "608", {}),
    ("Uranus", "planet", "Sun", 799, "799", {"j2": 3.51068e-3}),
    ("Miranda", "moon", "Uranus", 705, "705", {}),
    ("Ariel", "moon", "Uranus", 701, "701", {}),
    ("Umbriel", "moon", "Uranus", 702, "702", {}),
    ("Titania", "moon", "Uranus", 703, "703", {}),
    ("Oberon", "moon", "Uranus", 704, "704", {}),
    ("Neptune", "planet", "Sun", 899, "899", {"j2": 3.40843e-3, "j2_radius": 25225.0}),
    ("Triton", "moon", "Neptune", 801, "801", {}),
    ("Pluto", "dwarf", "Sun", 999, "999", {}),
    ("Charon", "moon", "Pluto", 901, "901", {}),
    ("Ceres", "asteroid", "Sun", 2000001, "1;", {}),
    ("Pallas", "asteroid", "Sun", 2000002, "2;", {"radius": 256.0}),
    ("Vesta", "asteroid", "Sun", 2000004, "4;", {}),
    ("Hygiea", "asteroid", "Sun", 2000010, "10;", {"radius": 216.5}),
    ("Eros", "asteroid", "Sun", 2000433, "433;", {"radius": 8.42}),
    ("Apophis", "asteroid", "Sun", None, "99942;", {"radius": 0.17, "gm": 4.1e-9, "note": EST}),
    ("Bennu", "asteroid", "Sun", None, "101955;", {"radius": 0.245, "gm": 4.89e-9}),
    ("Ryugu", "asteroid", "Sun", None, "162173;", {"radius": 0.448, "gm": 3.0e-8}),
    ("Halley", "comet", "Sun", None, "DES=1P;CAP;", {"radius": 5.5, "gm": 1.5e-5, "note": EST}),
    ("Encke", "comet", "Sun", None, "DES=2P;CAP;", {"radius": 2.4, "gm": 1.9e-6, "note": EST}),
    ("67P", "comet", "Sun", None, "DES=67P;CAP;", {"radius": 1.65, "gm": 6.66e-7}),
]


def get(url, params=None):
    if params:
        url += "?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read().decode()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def kernel(name):
    """Parse 'BODYnnn_KEY = ( a b c )' assignments from a NAIF text kernel."""
    text = "\n".join(re.findall(r"\\begindata(.*?)(?:\\begintext|$)", get(NAIF + name), re.S))
    out = {}
    # Single values may be written without parentheses.
    for key, many, single in re.findall(r"(BODY\d+_\w+)\s*=\s*(?:\(([^)]*)\)|(\S+))", text):
        out[key] = [float(v.replace("D", "E")) for v in (many or single).split()]
    return out


def orientation(pck, naif):
    """IAU pole and prime meridian, with periodic terms evaluated at the data epoch.

    The periodic (nutation/precession) terms matter: for Mars they move the pole by 1.6 deg.
    Returns (ra, dec, prime meridian at J2000, spin), degrees and degrees/day.
    """
    d = EPOCH_JD - 2451545.0
    T = d / 36525.0
    system = naif // 100 if naif and 100 < naif < 1000 else naif
    deg = int(pck.get(f"BODY{system}_MAX_PHASE_DEGREE", [1])[0])
    flat = pck.get(f"BODY{system}_NUT_PREC_ANGLES", [])
    angles = [math.radians(sum(c * T ** k for k, c in enumerate(flat[i:i + deg + 1])))
              for i in range(0, len(flat), deg + 1)]
    out = []
    for key, default, time_arg, fn in (("POLE_RA", 0.0, T, math.sin), ("POLE_DEC", 90.0, T, math.cos),
                                       ("PM", 0.0, d, math.sin)):
        poly = pck.get(f"BODY{naif}_{key}", [default, 0.0])
        terms = pck.get(f"BODY{naif}_NUT_PREC_{key.removeprefix('POLE_')}", [])
        periodic = sum(c * fn(a) for c, a in zip(terms, angles))
        if key == "PM":
            out += [poly[0] + periodic, poly[1]]
        else:
            out.append(sum(c * time_arg ** k for k, c in enumerate(poly)) + periodic)
    return out


def horizons(command):
    times = [EPOCH_JD] + [EPOCH_JD + d for d in REFERENCE_DAYS]
    text = get(HORIZONS, {
        "format": "text", "COMMAND": f"'{command}'", "OBJ_DATA": "'NO'",
        "EPHEM_TYPE": "'VECTORS'", "CENTER": "'500@0'", "REF_PLANE": "'ECLIPTIC'",
        "TLIST": "'" + " ".join(map(str, times)) + "'", "TIME_TYPE": "'TDB'",
        "VEC_TABLE": "'2'", "OUT_UNITS": "'KM-S'", "CSV_FORMAT": "'YES'",
    })
    if "$$SOE" not in text:
        raise RuntimeError(f"Horizons failed for {command}:\n{text}")
    rows = text.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()
    states = [[float(x) * 1000.0 for x in r.split(",")[2:8]] for r in rows]
    assert len(states) == len(times), command
    return states, re.search(r"Target body name: (.*?)\s*\{", text).group(1)


def main():
    DATA.mkdir(exist_ok=True)
    gm, pck = kernel("gm_de440.tpc"), kernel("pck00011.tpc")
    bodies = []
    for name, kind, parent, naif, cmd, extra in CATALOGUE:
        states, target = horizons(cmd)
        radii = pck.get(f"BODY{naif}_RADII")
        radius = extra.get("radius") or sum(radii) / 3
        eq = radii[0] if radii else radius
        ra, dec, pm, spin = orientation(pck, naif)
        bodies.append({
            "name": name, "kind": kind, "parent": parent, "horizons_target": target,
            "gm": extra.get("gm", gm.get(f"BODY{naif}_GM", [None])[0]) * 1e9,
            "radius": radius * 1e3, "equatorial_radius": eq * 1e3,
            "j2": extra.get("j2", 0.0), "j2_radius": extra.get("j2_radius", eq) * 1e3,
            "pole_ra_deg": ra, "pole_dec_deg": dec, "pm_deg": pm, "spin_deg_per_day": spin,
            "note": extra.get("note", ""), "state": states[0], "reference": states[1:],
        })
        print(f"{name:10s} <- {target}")
        time.sleep(0.2)
    (DATA / "solar_system.json").write_text(json.dumps({
        "source": "NASA/JPL Horizons, gm_de440.tpc, pck00011.tpc",
        "frame": "ICRF ecliptic J2000, origin Solar System Barycentre", "units": "m, m/s, m^3/s^2",
        "epoch_jd_tdb": EPOCH_JD, "reference_days": REFERENCE_DAYS, "bodies": bodies,
    }, indent=1))

    rows = []
    for cls, hmax in (("IMB,MBA,OMB", 11.2), ("TJN", 10.5), ("AMO,APO,ATE,IEO", 17.5)):
        r = json.loads(get(SBDB, {
            "fields": "full_name,class,epoch,e,a,i,om,w,ma,H,diameter", "full-prec": "true",
            "sb-class": cls, "sb-cdata": json.dumps({"AND": [f"H|LT|{hmax}"]}),
        }))
        print(cls, r["count"])
        for n, *v in r["data"]:
            if None in v[1:9]:
                continue
            rows.append([n.strip(), v[0]] + [float(x) for x in v[1:9]] + [float(v[9]) if v[9] else None])
    (DATA / "asteroids.json").write_text(json.dumps({
        "source": "NASA/JPL Small-Body Database Query API",
        "columns": ["name", "class", "epoch_jd", "e", "a_au", "i_deg", "node_deg", "argp_deg", "M_deg", "H", "diameter_km"],
        "rows": rows,
    }, separators=(",", ":")))
    print(len(rows), "asteroids")


if __name__ == "__main__":
    main()
