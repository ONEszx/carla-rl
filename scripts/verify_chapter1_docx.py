from docx import Document
from pathlib import Path
p=next(Path(r'D:\硕士毕业论文\论文攥写').glob('*.docx'))
d=Document(p)
print('paragraphs',len(d.paragraphs),'tables',len(d.tables),'chars',sum(len(x.text) for x in d.paragraphs),'placeholders',sum('【图占位' in x.text for x in d.paragraphs))
print('size',p.stat().st_size)
