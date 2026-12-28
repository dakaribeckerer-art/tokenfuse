Output assets/demo.gif
Set Shell "bash"
Set FontSize 14
Set Width 1180
Set Height 660
Set Padding 16
Set TypingSpeed 40ms

Type "PYTHONPATH=src .venv/bin/python demo/poc.py"
Enter
Sleep 4s
Type "PYTHONPATH=src .venv/bin/pytest -q"
Enter
Sleep 3s
