#!/usr/bin/env python3
"""
Quick Start - Process Status Monitor
Just run this to start the system immediately!
"""

import sys

def main():
    print("="*70)
    print("   PROCESS STATUS MONITOR - QUICK START")
    print("="*70)
    print("\nStarting the recommended system...")
    print("\nMonitoring:")
    print("  🟢 GREEN   = In Process")
    print("  🟡 YELLOW  = Paused/Finished")
    print("  🔴 RED     = Total Stop")
    print("\nControls:")
    print("  Q - Quit")
    print("  S - Save data")
    print("  R - Reset")
    print("  M - Show color masks")
    print("  P - Show predictions")
    print("\n" + "="*70 + "\n")
    
    try:
        # Check dependencies
        import cv2
        import numpy
        import sklearn
        
        # Import and run
        from src.system_1.integrated_monitor import IntegratedProcessMonitor
        
        monitor = IntegratedProcessMonitor()
        monitor.run()
        
    except ImportError as e:
        print("❌ Missing dependencies!")
        print(f"\nError: {e}")
        print("\nInstall required packages:")
        print("  pip install -r requirements.txt")
        print("\nOr:")
        print("  pip install opencv-python numpy scikit-learn")
        sys.exit(1)
        
    except FileNotFoundError:
        print("❌ Error: Required files not found!")
        print("\nMake sure these files are in the same directory:")
        print("  - integrated_monitor.py")
        print("  - process_status_detector.py")
        print("  - process_predictor.py")
        sys.exit(1)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nCommon issues:")
        print("  • Camera not connected or in use")
        print("  • Camera permissions not granted")
        print("  • Try running: python run.py (for menu options)")
        sys.exit(1)


if __name__ == "__main__":
    main()
