"""Replay a Pacific buoy network and recommend the next observation."""

import argparse
import json
from datetime import date

from .runtime import Lab


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--week", default="2022-06-26", help="Sunday, 2015-01-04 through 2022-12-25"
    )
    cli.add_argument(
        "--layout",
        default="integrated",
        choices=(
            "integrated",
            "monthly",
            "even",
            "farthest",
            "uncertainty",
            "refined",
            "resilient",
        ),
    )
    cli.add_argument("--budget", type=int, default=16)
    cli.add_argument(
        "--sites",
        type=int,
        nargs="*",
        help="override the preset with explicit station IDs",
    )
    cli.add_argument(
        "--drop", type=int, help="simulate loss of an active station by ID"
    )
    cli.add_argument("--json", action="store_true")
    args = cli.parse_args()
    lab = Lab()
    try:
        month = date.fromisoformat(args.week).month
        sites = (
            lab.preset(args.layout, args.budget, month).tolist()
            if args.sites is None
            else list(args.sites)
        )
        if args.drop is not None:
            if args.drop not in sites:
                raise ValueError("the dropped ID must be an active station")
            sites.remove(args.drop)
        snapshot = lab.replay(args.week, sites)
        next_site, gain = lab.suggest(month, sites)
    except ValueError as e:
        cli.error(str(e))
    result = {
        "week": args.week,
        "sites": sites,
        "readings": snapshot.readings.tolist(),
        "rmse": snapshot.rmse,
        "baseline": snapshot.baseline,
        "next_site": next_site,
        "location_east_north": lab.coordinates[next_site].tolist(),
        "expected_variance_reduction": gain,
    }
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    print(
        f"{args.week}    {len(sites)} simulated buoys    {len(lab.grid.targets)} scored cells"
    )
    print(f"Reconstruction RMSE   {snapshot.rmse:.4f} °C")
    print(f"Seasonal baseline     {snapshot.baseline:.4f} °C")
    print("Active stations      ", ", ".join(map(str, sites)) or "None")
    lon, lat = lab.coordinates[next_site]
    longitude = f"{lon:g}°E" if lon <= 180 else f"{360 - lon:g}°W"
    latitude = f"{abs(lat):g}°" + ("N" if lat > 0 else "S" if lat < 0 else "")
    print(f"Next site             {next_site}  ({latitude}, {longitude})")
    print(f"Expected reduction    {gain:.6f} °C² for the selected month")


if __name__ == "__main__":
    main()
