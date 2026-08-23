# Retraining Guide — Fix "Stock Photo Mango Images Rejected"

## Why This Problem Happens

Your disease model was trained on **controlled dataset photos** (named healthy_001.jpg,
healthy_002.jpg, etc.) — probably from Kaggle or a university dataset. These are
close-up, consistent field/lab photos.

When you upload **stock photos** (white background, professional lighting, clean images
from Google), the model has never seen this style. It cannot confidently classify them,
so the confidence spreads across all 14 classes evenly with no clear winner.

The `app.py` rewrite already fixes the runtime behavior by making the **validator model
the sole judge** of mango vs. non-mango. But to get accurate disease classification on
diverse images, you should retrain as described below.

---

## Step 1 — Add Diverse Healthy Mango Images

Download 300–500 diverse images of **healthy mangoes** and add them to:

```
dataset/train/Fruit_Healthy/
```

Also add those same images to:

```
dataset/mango/
```

(The `dataset/mango/` folder is used to retrain the validator model.)

**Where to find images:**
- Google Images: search "mango fruit" → Tools → Creative Commons
- Kaggle: search "mango dataset"
- PlantVillage dataset
- Roboflow Universe: search "mango"

**Variety to include:**
- Stock photos on white background
- Field photos on dark/dirt background
- Single mango, multiple mangoes
- Different mango varieties (green, yellow, red, orange)
- Different angles (side view, top view, close-up, further away)
- With and without leaf attached
- Slightly blurry, bright, dark — real-world conditions

Target: at least 400 total images in Fruit_Healthy (currently you have 205).

---

## Step 2 — Add Diverse Leaf Images (Optional but Recommended)

Similarly, add more diverse Leaf_Healthy images to:

```
dataset/train/Leaf_Healthy/
dataset/mango/
```

Include: different lighting, different mango tree varieties, single leaf, multiple leaves,
partial leaves, leaves with slight yellowing (still healthy), different backgrounds.

---

## Step 3 — Remove Invalid Class from Disease Model

The Invalid class in the disease model causes confusion. The validator model already
handles invalid image detection. Having Invalid in the disease model makes it compete
with the validator.

**Delete these folders** (or rename them by adding an underscore prefix):

```
dataset/train/Invalid/        → rename to _Invalid/ (or delete)
dataset/train/Invalid_Leaf/   → rename to _Invalid_Leaf/ (or delete)
dataset/train/Invalid_Fruit/  → rename to _Invalid_Fruit/ (or delete)
```

After removing Invalid, your disease model will have **13 classes** (5 Fruit + 8 Leaf).

---

## Step 4 — Retrain the Disease Model

```bash
python models/train_model.py
```

This will:
- Read all classes from dataset/train/
- Save new class_names.json (now 13 classes, no Invalid)
- Save new mango_disease_model.keras

---

## Step 5 — Retrain the Validator Model

The validator model needs to see your diverse new images too:

```bash
python models/train_validation.py
```

This uses:
- dataset/mango/   → positive class (all mango images)
- dataset/invalid/ → negative class (non-mango images)

Make sure dataset/invalid/ has at least 500–1000 diverse non-mango images:
- Other fruits (apple, banana, orange, papaya — these look similar to mango!)
- Vegetables
- Animals
- Indoor objects
- Outdoor scenes
- Other plant leaves (not mango)

---

## Step 6 — Test After Retraining

Use the diagnostic script on the images that were previously rejected:

```bash
python diagnose.py path/to/stock_mango_photo.jpg
```

You should see:
- Validator score > 0.05 (mango confirmed)
- Top class: Fruit_Healthy (or a disease class if diseased)
- Decision: Accepted

---

## Summary Table

| What to add                        | Where                           | How many   |
|------------------------------------|---------------------------------|------------|
| Diverse healthy mango fruit photos | dataset/train/Fruit_Healthy/    | 300–500    |
| Same images for validator          | dataset/mango/                  | same files |
| Non-mango images (diverse)         | dataset/invalid/                | 500–1000   |
| Remove Invalid class               | delete dataset/train/Invalid/   | —          |

After adding data, run:
1. `python models/train_model.py`      ← retrain disease classifier
2. `python models/train_validation.py` ← retrain mango vs. invalid validator
