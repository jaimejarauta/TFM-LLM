import re

file_path = r'c:\Users\jarauta\Desktop\LLMs\TFM-LLM\TFM_Jaime_Jarauta\Chapters\F.0-Recovered-TikZ-Diagrams\recovered_tikz.tex'
try:
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()

    # Find all figures using regex and keep positions
    pattern = re.compile(r'\\begin\{figure\}.*?\\end\{figure\}\n?', re.DOTALL)
    
    figures = list(pattern.finditer(text))
    indices_to_remove = {0, 1, 2, 4, 8} # 0-indexed for 1, 2, 3, 5, 9
    
    new_text = ""
    last_end = 0
    for i, match in enumerate(figures):
        if i not in indices_to_remove:
            new_text += text[last_end:match.end()]
        else:
            new_text += text[last_end:match.start()]
            print(f'Removing figure {i+1}')
        last_end = match.end()
    new_text += text[last_end:]
    
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(new_text)
except Exception as e:
    print('Error:', e)
