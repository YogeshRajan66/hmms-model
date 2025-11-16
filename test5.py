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
JWT_COOKIE = "by_pass"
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


import networkx as nx
import matplotlib.pyplot as plt

# ---------- Display Strongly Connected Components for Friend Preferences ----------
def display_friend_components(students):
    print("\n🔗 STUDENT PREFERENCE STRONGLY CONNECTED COMPONENTS")
    print("=" * 80)
    
    # Create graph for friend preferences
    G = nx.DiGraph()
    reg_to_name = {s["register-number"]: s["name"] for s in students}
    
    # Add nodes and edges based on preferences
    for s in students:
        student_reg = s["register-number"]
        student_name = s["name"]
        G.add_node(student_reg, name=student_name)
        
        for preferred_mate in s["prefered-room-mates"]:
            if preferred_mate in reg_to_name:
                G.add_edge(student_reg, preferred_mate)
    
    # Find strongly connected components
    scc = list(nx.strongly_connected_components(G))
    
    if not scc:
        print("❌ No strongly connected components found in friend preferences")
        return
    
    print(f"📊 Found {len(scc)} strongly connected component(s)")
    print("-" * 80)
    
    for i, component in enumerate(scc, 1):
        print(f"\n🔷 Component {i} (Size: {len(component)}):")
        print("-" * 40)
        for reg in component:
            student_name = reg_to_name.get(reg, "Unknown")
            # Find preferences within this component
            preferences = []
            for pref in next(s for s in students if s["register-number"] == reg)["prefered-room-mates"]:
                if pref in component:
                    pref_name = reg_to_name.get(pref, "Unknown")
                    preferences.append(pref_name)
            
            pref_text = ", ".join(preferences) if preferences else "None within component"
            print(f"  👤 {student_name} ({reg})")
            print(f"     → Prefers within component: {pref_text}")

# ---------- Display K-means Clustering Results ----------
def display_kmeans_clusters(students):
    print("\n🎯 K-MEANS CLUSTERING RESULTS")
    print("=" * 80)
    
    # Filter only non-allocated students for clustering (as in original logic)
    reg_to_student = {s["register-number"]: s for s in students}
    visited = set()
    
    # Mark students who have friend preferences (simulating original logic)
    for s in students:
        if s["register-number"] in visited:
            continue
        visited.add(s["register-number"])
        for mate in s["prefered-room-mates"]:
            if mate in reg_to_student:
                visited.add(mate)
    
    # Remaining students for clustering
    remaining = [s for s in students if s["register-number"] not in visited]
    
    if not remaining:
        print("✅ All students were allocated via friend groups - no clustering needed")
        return
    
    print(f"📊 Students for clustering: {len(remaining)}")
    print("-" * 80)
    
    # Prepare features for clustering (same as original)
    from sklearn.preprocessing import LabelEncoder
    import numpy as np
    
    # Convert features
    for s in remaining:
        s["wakeup"] = time_to_minutes(s["wakeup-time"])
        s["sleep"] = time_to_minutes(s["sleep-time"])
    
    enc = LabelEncoder()
    study_encoded = enc.fit_transform([s["study-habit"] for s in remaining])
    dept_encoded = enc.fit_transform([s["department"] for s in remaining])
    year_encoded = enc.fit_transform([s["year"] for s in remaining])
    
    X = np.array([[s["wakeup"], s["sleep"], study_encoded[i], dept_encoded[i], year_encoded[i]]
                  for i, s in enumerate(remaining)])
    
    # Determine optimal clusters
    avg_capacity = 4  # Assuming average room capacity
    num_clusters = max(1, int(len(remaining) / avg_capacity))
    
    print(f"🔢 Using {num_clusters} clusters for {len(remaining)} students")
    print(f"📏 Feature matrix shape: {X.shape}")
    print("-" * 80)
    
    # Perform K-means clustering
    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    
    # Display cluster results
    clusters = {}
    for label, student in zip(labels, remaining):
        clusters.setdefault(label, []).append(student)
    
    for cluster_id, cluster_students in clusters.items():
        print(f"\n📦 Cluster {cluster_id + 1} (Size: {len(cluster_students)}):")
        print("-" * 40)
        
        # Calculate cluster centroids and characteristics
        wakeup_times = [s["wakeup"] for s in cluster_students]
        sleep_times = [s["sleep"] for s in cluster_students]
        departments = [s["department"] for s in cluster_students]
        study_habits = [s["study-habit"] for s in cluster_students]
        years = [s["year"] for s in cluster_students]
        
        avg_wakeup = np.mean(wakeup_times)
        avg_sleep = np.mean(sleep_times)
        
        print(f"  ⏰ Avg Wake-up: {int(avg_wakeup//60):02d}:{int(avg_wakeup%60):02d}")
        print(f"  🌙 Avg Sleep: {int(avg_sleep//60):02d}:{int(avg_sleep%60):02d}")
        print(f"  🎓 Departments: {', '.join(set(departments))}")
        print(f"  📚 Study Habits: {', '.join(set(study_habits))}")
        print(f"  🎯 Years: {', '.join(set(years))}")
        
        print("  Students:")
        for student in cluster_students:
            wakeup_str = f"{int(student['wakeup']//60):02d}:{int(student['wakeup']%60):02d}"
            sleep_str = f"{int(student['sleep']//60):02d}:{int(student['sleep']%60):02d}"
            print(f"    👤 {student['name']} | Wake: {wakeup_str} | Sleep: {sleep_str} | "
                  f"Dept: {student['department']} | Study: {student['study-habit']}")

# ---------- Enhanced Main Runner ----------
if __name__ == "__main__":
    print("📡 Fetching hostel structure...")
    hostel, blocks, rooms = get_hostel_structure()
    print(f"✅ Hostel: {hostel['name']} ({len(blocks)} blocks, {len(rooms)} rooms)")

    print("📂 Reading student CSV...")
    students = read_students_from_csv(CSV_FILE)
    print(f"✅ Loaded {len(students)} students from {CSV_FILE}")

    # Display analysis before allocation
    display_friend_components(students)
    display_kmeans_clusters(students)
    
    print("\n⚙️ Running friend-aware allocation algorithm...")
    allocation, unallocated = allocate_rooms(students, rooms)

    print("\n✅ Allocation completed!")
    #display_results(allocation, unallocated)