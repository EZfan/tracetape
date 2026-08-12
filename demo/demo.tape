# Render the README GIF with:  vhs demo/demo.tape   (requires vhs + a tty)
# If you don't have vhs, the verbatim output is in the README and ARCHITECTURE.

Output demo.gif
Set FontSize 14
Set Width 1100
Set Height 520
Set Padding 16

Type "tt record demo -- python examples/simple_agent.py"
Enter
Sleep 1500ms

Type "tt replay demo -- python examples/simple_agent.py"
Enter
Sleep 1500ms

Type "tt diff v1 v2"
Enter
Sleep 1500ms
