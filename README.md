# Hand-Gesture 3D Drawing Controller

A real-time hand gesture tracking system that enables intuitive 3D object creation and manipulation in OpenSCAD using hand gestures.

## 📋 Features

This script tracks your hands and creates one of three 3D objects/models in OpenSCAD:
- **CYLINDER**
- **CUBE**
- **TRIANGULAR CYLINDER**

## 🎮 Controls

| # | Function | Left Hand | Right Hand | Additional Notes |
|---|----------|-----------|------------|-------------------|
| 1 | **Draw** | Open | Open | Create paths and shapes in real-time |
| 2 | **Hold** | Closed | Open | Pauses drawing. Reopening left hand resets on-screen drawing (not saved) |
| 3 | **Rotate** | Closed | Closed | Rotate right wrist to adjust rotation degree (Y-axis only for now) |
| 4 | **Reset** | Out of Frame | — | Saves current object information to .scad file and updates simulation |
| 5 | **Screen Reset** | — | Out of Frame | Clears the current drawing and refreshes the .scad file |

## 🔄 Multiple Shapes Implementation

### Default Behavior
Once you draw and reset a shape, its trajectory and rotation degree are automatically saved to a list.

### Stacking System
- Subsequent shapes are **stacked along the Z-Axis** (by default)
- Each new shape is positioned above the previous one

### Clearing
- When **Screen Reset** is applied, the list is cleared and the simulation resets completely

## 🚀 Getting Started

1. Install required dependencies
2. Connect a hand-tracking device (e.g., webcam)
3. Run the gesture.py script
4. Use the hand gestures above to create and manipulate 3D objects
5. View your creations in OpenSCAD

## 📝 Notes

- Currently, rotation is constrained to the Y-axis. Future versions may support full 3D rotation.
- Shape stacking is along the Z-axis by default for organized composition.
