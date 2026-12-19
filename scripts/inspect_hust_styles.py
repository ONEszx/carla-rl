from docx import Document
from pathlib import Path
p=Path(r'C:\Users\Administrator\xwechat_files\wxid_0rf5k4z0828b22_43e1\msg\file\2026-12\理工科-硕士-华中科技大学学位论文参考模板(1).docx')
d=Document(p)
for i,s in enumerate(d.styles):
    if s.type==1 and (s.name.startswith('Heading') or '标题' in s.name or s.name in ['正文','Body Text','Normal']):
        print(i,s.name, 'font',s.font.name,'size',s.font.size.pt if s.font.size else None,'bold',s.font.bold)
for i,sec in enumerate(d.sections): print('section',i,sec.page_width,sec.page_height,sec.top_margin,sec.bottom_margin,sec.left_margin,sec.right_margin)
