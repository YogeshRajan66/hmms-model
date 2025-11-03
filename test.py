import requests
import csv
import json
import itertools
from datetime import datetime

# ---------------------- CONFIG -----------------------
HOSTEL_ID = "68f6798247c92393d0097e4f"
BASE_URL = "http://localhost:3001"
CSV_FILE = "paid-students-form.csv"
JWT_COOKIE = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiI2OGZmY2E4MjhmMmEwN2RmNDIxMDE0MWYiLCJyZWdpc3Rlck5vIjoiNzE3NzIyMTczMDMiLCJyb2xlIjoic3R1ZGVudCIsImlhdCI6MTc2MjE5Mjc4OCwiZXhwIjoxNzYyMjc5MTg4fQ.2yxs6qFSI30zIcNAHJoGuhov0TGsz5SlMaz3CEyMFg0"
# -----------------------------------------------------

session = requests.Session()
session.cookies.set("jwt", JWT_COOKIE)


def get_hostel_structure():
    """Fetch hostel, blocks, and rooms using your existing API"""
    hostel = session.get(f"{BASE_URL}/hostel/{HOSTEL_ID}").json()["data"]
    blocks = session.get(f"{BASE_URL}/hostel/{HOSTEL_ID}/block").json()["data"]

    all_rooms = []
    for block in blocks:
        rooms_data = session.get(f"{BASE_URL}/blocks/{block['id']}/rooms").json()["data"]
        for r in rooms_data:
            r["blockName"] = block["name"]
        all_rooms.extend(rooms_data)
    return hostel, blocks, all_rooms


def read_students_from_csv(file_path):
    """Load student preferences from CSV"""
    students = []
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            students.append(row)
    return students


def time_to_minutes(t):
    try:
        return int(datetime.strptime(t.strip(), "%H:%M:%S").hour) * 60 + int(datetime.strptime(t.strip(), "%H:%M:%S").minute)
    except:
        return 0


def compatibility(a, b):
    score = 0
    if b["register-number"].strip() in a["prefered-room-mates"]:
        score += 50
    wake_diff = abs(a["wakeup"] - b["wakeup"])
    sleep_diff = abs(a["sleep"] - b["sleep"])
    if wake_diff <= 120:
        score += 20
    if sleep_diff <= 120:
        score += 20
    if a["study-habit"].strip().lower() == b["study-habit"].strip().lower():
        score += 15
    if a["department"].strip().lower() == b["department"].strip().lower():
        score += 10
    if a["year"].strip() == b["year"].strip():
        score += 5
    return score


def allocate(students, rooms):
    """Main allocation logic"""
    for s in students:
        s["wakeup"] = time_to_minutes(s["wakeup-time"])
        s["sleep"] = time_to_minutes(s["sleep-time"])
        s["prefered-room-mates"] = [x.strip() for x in str(s["prefered-room-mates"]).split(",") if x.strip()]

    ground_rooms = [r for r in rooms if r["floorNo"] == 0]
    others = [r for r in rooms if r["floorNo"] != 0]

    allocation = []
    unallocated = []

    challenged = [s for s in students if s["physically-challenged"].lower() == "yes"]
    normal = [s for s in students if s["physically-challenged"].lower() != "yes"]

    # Physically challenged first
    for s in challenged:
        if ground_rooms:
            room = ground_rooms.pop(0)
            allocation.append({
                "student": s["name"],
                "register-number": s["register-number"],
                "roomNo": room["roomNo"],
                "floor": room["floorNo"],
                "block": room["blockName"]
            })
        else:
            unallocated.append(s["name"])

    # Compatibility grouping
    pairs = [(a, b, compatibility(a, b)) for a, b in itertools.combinations(normal, 2)]
    pairs.sort(key=lambda x: x[2], reverse=True)

    grouped = set()
    clusters = []

    for a, b, score in pairs:
        if score < 30:
            continue
        if a["register-number"] not in grouped and b["register-number"] not in grouped:
            clusters.append([a, b])
            grouped.add(a["register-number"])
            grouped.add(b["register-number"])

    for s in normal:
        if s["register-number"] not in grouped:
            clusters.append([s])

    # Allocate clusters to rooms
    for cluster in clusters:
        if not others:
            break
        room = others.pop(0)
        for s in cluster[: room["maxCapacity"]]:
            allocation.append({
                "student": s["name"],
                "register-number": s["register-number"],
                "roomNo": room["roomNo"],
                "floor": room["floorNo"],
                "block": room["blockName"]
            })

    return allocation, unallocated


def display_results(allocation, unallocated):
    print("\n🏠 FINAL ROOM ALLOCATION RESULT 🏠")
    print("=" * 60)
    for a in allocation:
        print(
            f"Student: {a['student']} ({a['register-number']})  →  Block {a['block']} | Room {a['roomNo']} | Floor {a['floor']}"
        )

    if unallocated:
        print("\n⚠️ UNALLOCATED STUDENTS ⚠️")
        for name in unallocated:
            print(" -", name)


if __name__ == "__main__":
    print("📡 Fetching hostel structure...")
    hostel, blocks, rooms = get_hostel_structure()

    print(f"✅ Hostel: {hostel['name']} ({len(blocks)} blocks, {len(rooms)} rooms)")

    print("📂 Reading student CSV...")
    students = read_students_from_csv(CSV_FILE)
    print(f"✅ Loaded {len(students)} students from {CSV_FILE}")

    print("⚙️ Running allocation algorithm...")
    allocation, unallocated = allocate(students, rooms)

    print("\n✅ Allocation completed!")
    display_results(allocation, unallocated)
