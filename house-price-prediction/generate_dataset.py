import pandas as pd
import random

rows = []

# 🔹 Size-based house images (NO RANDOM LANDSCAPES)
small_house_images = [
    "https://images.unsplash.com/photo-1570129477492-45c003edd2be",
    "https://images.unsplash.com/photo-1605276374104-dee2a0ed3cd6"
]

medium_house_images = [
    "https://images.unsplash.com/photo-1568605114967-8130f3a36994",
    "https://images.unsplash.com/photo-1600585154340-be6161a56a0c"
]

big_house_images = [
    "https://images.unsplash.com/photo-1600607687939-ce8a6c25118c",
    "https://images.unsplash.com/photo-1600585154526-990dced4db0d"
]

luxury_house_images = [
    "https://images.unsplash.com/photo-1600047509358-9dc75507daeb",
    "https://images.unsplash.com/photo-1600585152915-d208bec867a1"
]

# 🔹 Generate 1200 rows
for _ in range(1200):

    location = random.choice(['Urban', 'Suburban', 'Rural'])

    # Area
    area = random.randint(800, 2600)

    # Bedrooms
    bedrooms = max(1, area // 450)

    if bedrooms == 1:
        bathrooms = 1

    elif bedrooms == 2:
        bathrooms = 2   # FIXED (no randomness)

    elif bedrooms == 3:
        bathrooms = 2

    else:
        bathrooms = 3

    # Age
    age = random.randint(1, 10)

    # 🔹 Price per sqft
    if location == 'Urban':
        base_rate = random.randint(5500, 6500)

    elif location == 'Suburban':
        base_rate = random.randint(4000, 5000)

    else:
        base_rate = random.randint(2500, 3500)

    # 🔹 Price calculation
    price = area * base_rate

    # Age impact
    price -= age * random.randint(30000, 60000)

    # Noise
    price += random.randint(-200000, 200000)

    # Prevent negative values
    price = max(price, 1000000)

    # 🔥 Image logic (AREA-BASED ONLY)
    if area < 1000:
        image = random.choice(small_house_images)

    elif area < 2000:
        image = random.choice(medium_house_images)

    elif area < 2600:
        image = random.choice(big_house_images)

    else:
        image = random.choice(luxury_house_images)

    rows.append([area, bedrooms, bathrooms, location, age, price, image])


# 🔹 Create DataFrame
df = pd.DataFrame(rows, columns=[
    'area', 'bedrooms', 'bathrooms', 'location', 'age', 'price', 'image'
])

# 🔹 Save CSV
df.to_csv("dataset.csv", index=False)

print("✅ Dataset created successfully with 1200 rows + proper house images!")