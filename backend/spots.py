"""Parking layout of the CU yard: 40 spots in 7 zones.

Coordinates are in decimetres (1 unit = 10 cm):
x grows east from the building facade, z grows south from the north wing.
The geometry was traced from top-down views of 360° photos (Oct 2020)
and confirmed by the team; distances are accurate to about 0.5-1 m.
"""


def _rect(spot_id, x0, x1, z0, z1):
    return [[x0, z0], [x1, z0], [x1, z1], [x0, z1]]


def build_spots():
    spots = []

    def add(spot_id, zone, kind, pts, spot_type="regular"):
        spots.append({"id": spot_id, "zone": zone, "kind": kind,
                      "type": spot_type, "pts": pts})

    # A: north corner, ground level, perpendicular
    for i, (a, b) in enumerate([(3, 39), (39, 65), (65, 90)]):
        add(f"A{i+1}", "A", "perpendicular", _rect(None, 14, 63, a, b))
    # B: raised pad along the building, perpendicular
    for i in range(10):
        z0 = 90 + i * 26.4
        add(f"B{i+1}", "B", "perpendicular", _rect(None, 3, 56, z0, z0 + 26.4))
    # C: parallel spot by the fence, for disabled drivers
    add("C1", "C", "parallel", _rect(None, 122, 147, 72, 140), "disabled")
    # D: angled spots along the fence, slanting north
    lines = [[[106, 142 + i * 31 + 33], [147, 142 + i * 31]] for i in range(7)]
    for i in range(6):
        add(f"D{i+1}", "D", "angled",
            [lines[i][0], lines[i][1], lines[i + 1][1], lines[i + 1][0]])
    # E: south row along the building, perpendicular
    for i in range(13):
        z0 = 568 + i * 26.6
        add(f"E{i+1}", "E", "perpendicular", _rect(None, 3, 55, z0, z0 + 26.6))
    # F: parallel spots along the technical building
    for i in range(3):
        add(f"F{i+1}", "F", "parallel", _rect(None, 106, 129, 613 + i * 62, 675 + i * 62))
    # G: angled spots in front of the mesh cage, slanting south
    glines = [[[109, 802 + i * 30], [147, min(802 + i * 30 + 24, 937)]] for i in range(5)]
    for i in range(4):
        add(f"G{i+1}", "G", "angled",
            [glines[i][0], glines[i][1], glines[i + 1][1], glines[i + 1][0]])

    # Proposed VIP spots: closest to the plaza and the main entrance.
    for s in spots:
        if s["id"] in ("E1", "E2"):
            s["type"] = "vip"
    return spots
