students = [
    {"name": "Aarav", "marks": 85},
    {"name": "Bhavna", "marks": 55},
    {"name": "Chirag", "marks": 72},
    {"name": "Diya", "marks": 90},
    {"name": "Eshan", "marks": 40},
]

average = sum(s["marks"] for s in students) / len(students)
print("Average marks:", average)

above_average = [s for s in students if s["marks"] > average]
print("Students above average:")
for s in above_average:
    print(" ", s["name"], "-", s["marks"])

graded = [
    {**s, "grade": "A" if s["marks"] >= 80 else ("B" if s["marks"] >= 60 else "C")}
    for s in students
]
print("\nAll students with grades:")
for s in graded:
    print(f"  {s['name']}: {s['marks']} -> {s['grade']}")
