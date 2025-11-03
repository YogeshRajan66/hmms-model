import requests
import csv
import json
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans
from datetime import datetime

# ---------------------- CONFIG -----------------------
HOSTEL_ID = "68f6798247c92393d0097e4f"
BASE_URL = "http://localhost:3001"
CSV_FILE = "paid-students-form.csv"
JWT_COOKIE = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiI2OGZmY2E4MjhmMmEwN2RmNDIxMDE0MWYiLCJyZWdpc3Rlck5vIjoiNzE3NzIyMTczMDMiLCJyb2xlIjoic3R1ZGVudCIsImlhdCI6MTc2MjE5Mjc4OCwiZXhwIjoxNzYyMjc5MTg4fQ.2yxs6qFSI30zIcNAHJoGuhov0TGsz5SlMaz3CEyMFg0"
# ----------------------------------------------------

session = requests.Session()
session.cookies.set("jwt", JWT_COOKIE)


# ---------- Helper functions ----------
def get_hostel_structure():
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
    students = []
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            students.append(row)
    return students


def time_to_minutes(t):
    try:
        d = datetime.strptime(t.strip(), "%H:%M:%S")
        return d.hour * 60 + d.minute
    except:
        return 0


# ---------- Friend-Aware Allocation ----------
def allocate_rooms(students, rooms):
    for s in students:
        s["wakeup"] = time_to_minutes(s["wakeup-time"])
        s["sleep"] = time_to_minutes(s["sleep-time"])
        s["physically-challenged"] = s["physically-challenged"].strip().lower() == "yes"
        s["prefered-room-mates"] = [x.strip() for x in str(s.get("prefered-room-mates", "")).split(",") if x.strip()]

    challenged = [s for s in students if s["physically-challenged"]]
    normal = [s for s in students if not s["physically-challenged"]]

    # Ground and other rooms
    ground_rooms = [r for r in rooms if r["floorNo"] == 0]
    other_rooms = [r for r in rooms if r["floorNo"] != 0]

    allocation = []
    unallocated = []

    # ---------- Allocate physically challenged ----------
    for s in challenged:
        if not ground_rooms:
            unallocated.append(s["name"])
            continue
        room = ground_rooms.pop(0)
        allocation.append({
            "student": s["name"],
            "register-number": s["register-number"],
            "roomNo": room["roomNo"],
            "block": room["blockName"],
            "floor": room["floorNo"]
        })

    # ---------- Friend Groups ----------
    reg_to_student = {s["register-number"]: s for s in normal}
    visited = set()
    friend_groups = []

    for s in normal:
        if s["register-number"] in visited:
            continue
        group = [s]
        visited.add(s["register-number"])
        for mate in s["prefered-room-mates"]:
            if mate in reg_to_student and mate not in visited:
                group.append(reg_to_student[mate])
                visited.add(mate)
        friend_groups.append(group)

    # ---------- Remaining students for clustering ----------
    remaining = [s for s in normal if s["register-number"] not in visited]

    # ---------- Clustering ----------
    if remaining:
        enc = LabelEncoder()
        study_encoded = enc.fit_transform([s["study-habit"] for s in remaining])
        dept_encoded = enc.fit_transform([s["department"] for s in remaining])
        year_encoded = enc.fit_transform([s["year"] for s in remaining])
        X = np.array([[s["wakeup"], s["sleep"], study_encoded[i], dept_encoded[i], year_encoded[i]]
                      for i, s in enumerate(remaining)])
        avg_capacity = np.mean([r["maxCapacity"] for r in other_rooms]) or 1
        num_clusters = max(1, int(len(remaining) / avg_capacity))
        kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)

        clusters = {}
        for label, student in zip(labels, remaining):
            clusters.setdefault(label, []).append(student)

        # Add clustered groups to friend_groups
        for group in clusters.values():
            friend_groups.append(group)

    # ---------- Allocate friend/cluster groups to rooms ----------
    for group in friend_groups:
        i = 0
        while i < len(group):
            # find a room with enough remaining capacity
            for room in other_rooms:
                space = room["maxCapacity"] - len([s for s in allocation if s["roomNo"] == room["roomNo"]])
                if space > 0:
                    take = group[i:i+space]
                    for s in take:
                        allocation.append({
                            "student": s["name"],
                            "register-number": s["register-number"],
                            "roomNo": room["roomNo"],
                            "block": room["blockName"],
                            "floor": room["floorNo"]
                        })
                    i += len(take)
                    break
            else:
                # no room left
                unallocated.extend([s["name"] for s in group[i:]])
                break


    return allocation, unallocated


def display_results(allocation, unallocated):
    # Group students by room
    rooms_dict = {}
    for a in allocation:
        key = (a["block"], a["roomNo"], a["floor"])
        rooms_dict.setdefault(key, []).append(a)

    print("\n🏠 FINAL ROOM ALLOCATION RESULT 🏠")
    print("=" * 60)

    for (block, roomNo, floor), students_in_room in rooms_dict.items():
        print(f"\n🏢 Block: {block} | Room: {roomNo} | Floor: {floor} | Capacity: {len(students_in_room)}")
        print("-" * 60)
        for s in students_in_room:
            print(f"👤 {s['student']} ({s['register-number']})")
        print("-" * 60)

    if unallocated:
        print("\n⚠️ UNALLOCATED STUDENTS ⚠️")
        print("-" * 60)
        for name in unallocated:
            print(f"❌ {name}")
        print("-" * 60)



# ---------- Main Runner ----------
if __name__ == "__main__":
    print("📡 Fetching hostel structure...")
    hostel, blocks, rooms = get_hostel_structure()
    print(f"✅ Hostel: {hostel['name']} ({len(blocks)} blocks, {len(rooms)} rooms)")

    print("📂 Reading student CSV...")
    students = read_students_from_csv(CSV_FILE)
    print(f"✅ Loaded {len(students)} students from {CSV_FILE}")

    print("⚙️ Running friend-aware allocation algorithm...")
    allocation, unallocated = allocate_rooms(students, rooms)

    print("\n✅ Allocation completed!")
    display_results(allocation, unallocated)
