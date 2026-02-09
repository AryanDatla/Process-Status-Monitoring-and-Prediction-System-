# Quick Setup Guide

## 🚀 Three Ways to Run the System

### Method 1: Super Quick Start ⚡ (Recommended for first-time users)

```
python start.py
```

This immediately launches the **Process Status Monitor** with ML predictions (the recommended system).

**Perfect for:** Quick testing, getting started fast

---

### Method 2: Interactive Menu 📋 (Most Flexible)

```
python run.py
```

This shows an interactive menu where you can choose:
1. Process Monitor with Predictions (recommended)
2. Basic Process Detector (no predictions)
3. Generic Color Detector (red/green only)
4. Test System (no camera needed)
5. Analyze Saved Data

**Perfect for:** Exploring options, testing different modes, analyzing data

---

## 📦 First Time Setup

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

Or manually:
```bash
pip install opencv-python numpy scikit-learn matplotlib pandas
```

### Step 2: Connect Camera

- Plug in USB webcam (or ensure built-in camera works)
- Test camera:
  ```bash
  python -c "import cv2; print('OK' if cv2.VideoCapture(0).isOpened() else 'Camera Error')"
  ```

### Step 3: Prepare Color Indicators

You need colored objects (for testing):
- **Easiest:** Colored paper (green, yellow, red)
- **Production:** LED indicators
- **Alternative:** Computer screen showing colors

### Step 4: Run!

```bash
python start.py
```

---

## 🎮 Using the System

### When the monitor starts:

1. **Show colored objects to camera**
   - Hold green paper → "In Process" detected
   - Hold yellow paper → "Paused/Finished" detected
   - Hold red paper → "Total Stop" detected

2. **Watch the display**
   - Top: Live camera feed with detection overlay
   - Bottom: Status panel with predictions

3. **Let it collect data**
   - Change colors every 5-30 seconds
   - After 15+ changes, predictions will appear

4. **Use keyboard controls**
   - `Q` - Quit and save
   - `S` - Save data now
   - `R` - Reset statistics
   - `M` - Show/hide color detection masks
   - `P` - Print prediction report (in terminal)

---

## 📊 Understanding the Display

### Status Panel Shows:

```
STATE: In Process              ← Current state
Duration: 45s                  ← How long in this state

PREDICTIONS:
  Remaining Time: 75s          ← Predicted time left
  Next State: Paused/Finished  ← What's coming next
  Confidence: 85%              ← How reliable

COLOR INDICATORS:
  ● In Process (green)         ← Currently active
  ○ Paused/Finished (yellow)   ← Inactive
  ○ Total Stop (red)           ← Inactive

SESSION STATISTICS:
  In Process: 350s (58%)       ← Time breakdown
  Paused/Finished: 150s (25%)
  Total Stop: 100s (17%)
```

---

## 🔧 Troubleshooting

### Camera not detected?

```bash
# Try different camera index
# Edit in the .py file or run menu option
```

**Solutions:**
- Check USB connection
- Close other camera apps (Zoom, Skype, etc.)
- Grant camera permissions (Settings → Privacy)
- Try `run.py` and it will check camera status

### Colors not detected?

**Press `M` key** to see color masks (should show white when color is visible)

**Then:**
- Increase lighting
- Move camera closer (30-50cm)
- Use brighter colors
- Check neutral background

### Predictions not showing?

This is normal! You need:
- 15+ state changes minimum
- 2-3 minutes of data collection
- Varied state durations

**Be patient** - keep changing colors and predictions will appear.

### Dependencies error?

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Or one by one:
```bash
pip install opencv-python
pip install numpy
pip install scikit-learn
pip install matplotlib
pip install pandas
```

---

## 💾 Data Management

### Auto-saved files:

- `process_status_data.json` - Manual save (S key)
- `auto_save_process_data.json` - Auto-saved every 5 min
- `final_process_data.json` - Saved on exit

### To analyze saved data:

**Option 1 - Use menu:**
```bash
python run.py
# Select option 5
```

**Option 2 - Direct:**
```bash
python analyze_data.py process_status_data.json
```

**Generates:**
- Text report in terminal
- Timeline plots (PNG files)
- Duration histograms
- State distribution charts
- Transition probability matrices

---

## 🎯 Quick Reference

### File Purpose

| File                         | What It Does                        |
|------------------------------|-------------------------------------|
| `start.py`                   | ⚡ Quick launch (recommended system) |
| `run.py`                     | 📋 Interactive menu (all options)   |
| `integrated_monitor.py`      | 🌟 Main monitor with predictions    |
| `process_status_detector.py` | 📊 Basic detector                   |
| `color_state_detector.py`    | 🔧 Generic red/green detector       |
| `test_system.py`             | 🧪 Test without camera              |
| `analyze_data.py`            | 📈 Data analysis tool               |

### Keyboard Shortcuts

| Key | Action                           |
|-----|----------------------------------|
| `Q` | Quit (saves automatically)       |
| `S` | Save data now                    |
| `R` | Reset all statistics             |
| `M` | Toggle mask view (debug)         |
| `P` | Print prediction report          |
| `C` | Calibration mode (some versions) |

### States Reference

| Color     | State           | When To Use                       |
|-----------|-----------------|-----------------------------------|
| 🟢 Green  | In Process      | Machine running, work in progress |
| 🟡 Yellow | Paused/Finished | Temporary hold, task complete     |
| 🔴 Red    | Total Stop      | Emergency, fault, shutdown        |

---

## 🏁 Getting Started Checklist

- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] Camera connected and working
- [ ] Colored paper/LEDs prepared (green, yellow, red)
- [ ] Good lighting in room
- [ ] Run `python start.py` or `python run.py`
- [ ] Show colors to camera
- [ ] Watch detection work (contours appear around colors)
- [ ] Let it collect 15+ state changes
- [ ] See predictions appear
- [ ] Press `S` to save data

---

## 📖 Next Steps

Once you have it running:

1. **Fine-tune for your setup**
   - Adjust HSV ranges if needed
   - Optimize detection sensitivity
   - Configure auto-save interval

2. **Production deployment**
   - Switch from paper to LEDs
   - Set up mounting for camera
   - Configure logging/alerts
   - Integrate with your system

3. **Advanced features**
   - Export data to database
   - Set up webhooks for alerts
   - Create custom dashboards
   - Add more color states

---

## 🆘 Need Help?

1. **Camera issues** → Run `python run.py` (shows camera status)
2. **Detection issues** → Press `M` key to debug
3. **Prediction issues** → Be patient, collect more data
4. **Installation issues** → Check Python version (3.8+)

For more help, see the full **README.md**

---

## 💡 Pro Tips

✅ **Start simple:** Use colored paper first, then upgrade to LEDs
✅ **Good lighting:** Bright, consistent lighting = better detection
✅ **Be patient:** Predictions need 2-3 minutes of data
✅ **Check confidence:** Only trust predictions with 60%+ confidence
✅ **Save often:** Press `S` to back up your data

❌ **Avoid:** Direct sunlight, dim colors, busy backgrounds, camera movement

---

**Ready? Let's go!**

```bash
python start.py
```

🎉 Show colored objects to your camera and watch it work!
