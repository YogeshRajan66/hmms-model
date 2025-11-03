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
# -----------------------------------------------------

session = requests.Session()
session.cookies.set("jwt", JWT_COOKIE)


# ---------- Helper functions ----------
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


# ---------- Main allocation logic ----------
def allocate_rooms(students, rooms):
    for s in students:
        s["wakeup"] = time_to_minutes(s["wakeup-time"])
        s["sleep"] = time_to_minutes(s["sleep-time"])
        s["physically-challenged"] = s["physically-challenged"].strip().lower() == "yes"

    # Separate physically challenged
    challenged = [s for s in students if s["physically-challenged"]]
    normal = [s for s in students if not s["physically-challenged"]]

    # Allocate ground floor rooms for physically challenged
    ground_rooms = [r for r in rooms if r["floorNo"] == 0]
    others = [r for r in rooms if r["floorNo"] != 0]

    allocation = []
    unallocated = []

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

    if not normal:
        return allocation, unallocated

    # Encode categorical fields
    enc = LabelEncoder()
    study_encoded = enc.fit_transform([s["study-habit"] for s in normal])
    dept_encoded = enc.fit_transform([s["department"] for s in normal])
    year_encoded = enc.fit_transform([s["year"] for s in normal])

    # Create numeric feature vectors
    X = np.array([[s["wakeup"], s["sleep"], study_encoded[i], dept_encoded[i], year_encoded[i]] 
                  for i, s in enumerate(normal)])

    # Estimate number of clusters
    avg_capacity = np.mean([r["maxCapacity"] for r in rooms])
    num_clusters = max(1, int(len(normal) / avg_capacity))

    # Apply KMeans
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)

    # Group students by cluster
    clusters = {}
    for label, student in zip(labels, normal):
        clusters.setdefault(label, []).append(student)

    # Allocate clusters to rooms
    for cluster in clusters.values():
        while cluster:
            if not others:
                unallocated.extend([s["name"] for s in cluster])
                break
            room = others.pop(0)
            group = cluster[: room["maxCapacity"]]
            cluster = cluster[room["maxCapacity"]:]
            for s in group:
                allocation.append({
                    "student": s["name"],
                    "register-number": s["register-number"],
                    "roomNo": room["roomNo"],
                    "block": room["blockName"],
                    "floor": room["floorNo"]
                })

    return allocation, unallocated


def display_results(allocation, unallocated):
    print("\n🏠 FINAL ROOM ALLOCATION RESULT 🏠")
    print("=" * 60)
    for a in allocation:
        print(f"✅ {a['student']} ({a['register-number']})  →  Block {a['block']} | Room {a['roomNo']} | Floor {a['floor']}")
    if unallocated:
        print("\n⚠️ UNALLOCATED STUDENTS ⚠️")
        for name in unallocated:
            print(" -", name)


# ---------- Main Runner ----------
if __name__ == "__main__":
    print("📡 Fetching hostel structure...")
    hostel, blocks, rooms = get_hostel_structure()
    print(f"✅ Hostel: {hostel['name']} ({len(blocks)} blocks, {len(rooms)} rooms)")

    print("📂 Reading student CSV...")
    students = read_students_from_csv(CSV_FILE)
    print(f"✅ Loaded {len(students)} students from {CSV_FILE}")

    print("⚙️ Running K-Means allocation algorithm...")
    allocation, unallocated = allocate_rooms(students, rooms)

    print("\n✅ Allocation completed!")
    display_results(allocation, unallocated)
