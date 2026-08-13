# Keyboard Controls

| Key | Action |
|-----|--------|
| **S** | Start simulation |
| **P** | Start presentation mode (automated demo) |
| **D** | Inject random localization drift |
| **Space** | Pause / resume |
| **R** | Reset simulation |
| **E** | Export report (PDF/CSV if reporting module available) |
| **F11** | Toggle fullscreen |
| **Esc** | Quit application |

## Typical demo flow

1. Launch: `python main.py`
2. Press **S** to start navigation, or **P** for full presentation
3. Press **D** to inject drift and watch confidence drop
4. Observe recovery, landmark selection, and learning updates
5. Press **P** again or restart to compare improved recovery after learning
