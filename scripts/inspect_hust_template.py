from docx import Document
from pathlib import Path
p=Path(r'C:\Users\Administrator\xwechat_files\wxid_0rf5k4z0828b22_43e1\msg\file\2026-12\理工科-硕士-华中科技大学学位论文参考模板(1).docx')
d=Document(p)
print('paragraphs',len(d.paragraphs),'tables',len(d.tables),'sections',len(d.sections))
for i,p in enumerate(d.paragraphs[:250]):
    t=p.text.strip()
    if t: print(f'{i}: [{p.style.name}] {t[:200]}')
