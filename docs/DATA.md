# Prepared Data and Concept Inputs

The public repository does not include dataset conversion scripts or generated concept resources.

## Prepared Dataset

The generic loader expects the following layout:

```text
DATA_ROOT/
  train/class_x/*.jpg
  val/class_x/*.jpg
  test/class_x/*.jpg
```

Folder names and class ordering must be consistent across all splits.

## Concept Bank

Create a JSON file that maps each attribute to its candidate concept phrases:

```json
{
  "color": ["red", "blue", "white"],
  "shape": ["round", "slender"]
}
```

Concepts are flattened in the insertion order of the JSON mapping.

## Class-Concept Matrix

Create a NumPy array with shape `[num_classes, num_concepts]` and save it as `.npy`. Each row contains the binary concept supervision for one class. Its concept order must exactly match the flattened concept-bank order.

Natural-image data preparation follows LaBo. Medical-image data preparation follows MVP-CBM.
