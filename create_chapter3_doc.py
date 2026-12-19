from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import Path
from xml.sax.saxutils import escape
from datetime import datetime, timezone

out = Path('第三章高层语义指导强化学习方案总结.docx')

paras = []
def p(text='', style=None, bold=False, align=None):
    paras.append(('p', text, style, bold, align))
def table(rows, widths=None):
    paras.append(('table', rows, widths))

p('第三章研究方案总结', 'Title', False, 'center')
p('基于视觉大模型高层语义指导的快慢协同自动驾驶决策方法', 'Subtitle', False, 'center')
p('方案版本：最小可行方案（MVP）', None, False, 'center')
p('')

p('一、研究动机与章节定位', 'Heading1')
p('第一章通过离线强化学习获得基础驾驶策略，第二章通过在线交互进一步优化策略性能与安全性。前两章形成的策略能够依据高频结构化状态输出连续控制动作，但在复杂交通场景中仍可能缺少显式的全局场景理解和短期高层目标。')
p('第三章不推翻前两章，而是在第二章策略基础上增加低频高层语义指导模块。视觉大模型负责根据更大范围的鸟瞰场景提出“未来短时间应该做什么”的高层子目标；底层强化学习策略负责结合实时状态决定“当前是否可执行以及具体如何执行”。')
p('核心研究问题：视觉大模型产生的短期结构化驾驶语义，能否通过语义一致性奖励有效指导高频强化学习策略，并改善复杂场景下的安全性、效率与决策稳定性？', None, True)

p('二、总体快慢协同架构', 'Heading1')
p('系统由低频高层语义模块、高频底层强化学习模块和实时安全门控模块组成。')
p('1. 慢系统（约1 Hz）：当前大范围语义BEV → 冻结的视觉大模型 → 结构化高层语义。', 'ListBullet')
p('2. 快系统（约10 Hz）：307维实时结构化状态 + 当前高层语义 → 条件RL策略 → 转向、油门和制动。', 'ListBullet')
p('3. 安全门控（实时）：检查车道可行性、车辆距离、TTC和碰撞风险，必要时否决或延迟高层建议。', 'ListBullet')
p('策略形式可表示为：a_t = π_cond(x_t, c_k)。其中x_t每0.1秒更新，c_k约每1秒更新。')

p('三、高层视觉大模型的输入与输出', 'Heading1')
p('3.1 输入：当前单张大范围语义鸟瞰图', 'Heading2')
p('第一版仅使用当前时刻的单张语义BEV，不强制加入历史轨迹、多帧图像或完整307维状态，以控制工程复杂度。BEV应至少包含道路边界、车道线、可行驶区域、自车位置与朝向、周围车辆位置与朝向，以及场景中存在的交通灯、行人或障碍物。')
p('关键要求：大模型看到的BEV范围应尽量比底层RL的局部结构化观测更完整，以避免高层语义只是重复编码底层已有信息。未来专家轨迹绝不能绘制到输入BEV中。')
p('3.2 输出：两个结构化高层语义字段', 'Heading2')
table([
    ['字段', '类别', '含义'],
    ['maneuver', 'keep_lane / lane_change_left / lane_change_right', '未来约1～2秒的局部横向意图'],
    ['speed_mode', 'accelerate / cruise / decelerate / stop', '未来约1～2秒的纵向速度意图'],
])
p('示例输出：{"maneuver":"keep_lane","speed_mode":"decelerate"}')
p('两个字段采用One-hot编码，共3+4=7维。底层策略输入由307维扩展为314维，或通过独立语义适配器进行特征残差融合。')
p('第一版暂不让大模型预测risk_level、interaction或confidence。风险由实时TTC、安全成本和底层状态直接计算；模型自报置信度也难以可靠校准。')

p('四、专家数据采集与伪语义标签生成', 'Heading1')
p('在CARLA中运行专家车辆，按时间同步采集当前BEV、307维状态、专家连续动作、未来短期轨迹、速度、车道ID、碰撞与越界等信息。')
p('每条高层训练样本遵循严格的因果划分：', None, True)
p('输入：t时刻的当前BEV（仅包含当前可观测信息）。', 'ListBullet')
p('标签：根据t至t+1～2秒的专家未来行为自动生成。', 'ListBullet')
p('未来轨迹只用于生成监督答案，不能进入模型输入，否则会产生未来信息泄漏。')
p('4.1 maneuver标签', 'Heading2')
p('未来窗口内车道ID基本不变 → keep_lane；进入左侧相邻车道 → lane_change_left；进入右侧相邻车道 → lane_change_right。不能仅根据瞬时方向盘角度判断变道，因为轻微转向可能只是车道纠偏。')
p('4.2 speed_mode标签', 'Heading2')
p('根据未来窗口内的速度变化生成：明显增速 → accelerate；速度基本稳定 → cruise；明显降速 → decelerate；窗口末速度接近零并持续保持 → stop。阈值应基于采集数据分布进行标定。')
p('这些标签应称为“基于专家未来轨迹生成的伪高层语义标签”，而不是绝对真实的驾驶员主观意图。')

p('五、高层模型训练与冻结', 'Heading1')
p('使用Qwen3-VL-2B等视觉语言模型，通过LoRA/SFT学习“当前BEV → 未来短期结构化语义”的映射。输出必须限制为固定JSON字段和固定类别集合。')
p('高层模型训练完成后冻结参数。在RL训练和部署期间，大模型不参与反向传播，只负责低频推理。需要特别区分：参数冻结不等于输出固定。随着每次输入BEV变化，高层语义会动态变化；同一条语义仅在约1秒更新间隔内保持。')

p('六、底层条件RL网络设计', 'Heading1')
p('推荐从第二章策略参数初始化，而不是重新随机训练。新增一个小型语义适配器，将7维One-hot语义映射为条件特征，并通过残差方式接入原策略。')
p('推荐形式：h = h_state + α·h_sem。其中h_state为原状态特征，h_sem为语义适配器输出，α初始设为0或较小值。这样第三章模型训练初期基本保持第二章策略行为，随后逐渐学习如何利用语义。')
p('Actor学习π(a|x,c)，Critic学习Q(x,c,a)。Replay Buffer需要保存(state, semantic, action, reward, next_state, next_semantic, done)。')
p('更新参数：Actor、Critic、语义适配器及必要的策略后端层。冻结参数：Qwen主体及其视觉编码器。')

p('七、安全门控的语义一致性奖励', 'Heading1')
p('单纯把语义拼接到RL输入中，RL可能学会忽略它。因此第三章引入小权重语义一致性奖励，使高层语义成为可学习的短期子目标。')
p('总奖励：r_total = r_base + λ_m·g_m·r_maneuver + λ_v·g_v·r_speed。')
p('其中r_base为前两章已有的进度、安全、车道保持和舒适性等奖励；r_maneuver为横向语义一致性；r_speed为纵向语义一致性；g_m和g_v为可行性/安全门控。安全惩罚的优先级必须高于语义一致性奖励。')
p('7.1 横向一致性奖励', 'Heading2')
p('keep_lane：奖励接近当前车道中心，抑制无意义横向振荡和不必要变道。')
p('lane_change_left/right：根据车辆到目标相邻车道中心的距离变化给予进度奖励，成功进入目标车道后给予完成奖励；不能简单奖励方向盘向左或向右。')
p('如果目标方向无车道、相邻车辆过近或TTC过小，则g_m=0：关闭变道一致性奖励，不惩罚底层延迟执行，并允许安全模块否决高层建议。')
p('7.2 纵向一致性奖励', 'Heading2')
p('将离散speed_mode转换为短期目标速度：accelerate对应当前速度加一个有限增量；cruise对应保持语义发布时的速度；decelerate对应当前速度减一个有限增量；stop对应目标速度为0。')
p('通过目标速度跟踪奖励，而不是直接奖励正负加速度，避免车辆无限加速或无限制动。如果前车过近、红灯或已达到限速，则g_v=0，关闭加速一致性奖励，安全减速优先。')
p('建议初期将语义奖励控制在总奖励量级的较小比例，例如约10%，再通过消融实验调整，防止语义目标压过基础安全目标。')

p('八、高低频协调机制', 'Heading1')
p('高层模型约每1秒根据最新BEV更新一次语义；底层RL约每0.1秒读取最新307维状态并输出动作。两个高层更新时刻之间采用最近一次有效语义保持（Zero-Order Hold）。')
p('高层语义保持期间，只有c_k保持不变，底层状态x_t仍每0.1秒变化，因此底层动作仍能根据实时情况调整。出现突发危险时不等待大模型更新，安全门控或底层策略立即处理。高层推理失败或语义超时时，应回退到第二章无语义策略或保守默认语义。')

p('九、推荐的分阶段训练流程', 'Heading1')
p('阶段1：在CARLA中采集专家BEV、状态、动作和未来轨迹数据。', 'ListNumber')
p('阶段2：利用未来1～2秒专家轨迹自动生成maneuver和speed_mode伪标签。', 'ListNumber')
p('阶段3：使用BEV—结构化语义数据对Qwen3-VL进行LoRA/SFT，并在独立验证集上评估Macro-F1、混淆矩阵和JSON合法率。', 'ListNumber')
p('阶段4：冻结高层模型，加载第二章Actor/Critic，新增零初始化语义适配器。', 'ListNumber')
p('阶段5：先使用专家语义训练条件RL，验证高层语义在理想情况下是否有价值。', 'ListNumber')
p('阶段6：使用冻结Qwen的预测语义进行在线交互训练，RL根据CARLA反馈更新Actor、Critic和语义适配器。', 'ListNumber')
p('阶段7：混入少量预测错误、语义缺失或扰动语义，提高底层策略对高层模型误差的鲁棒性。', 'ListNumber')
p('阶段8：进行完整系统评估，高层1 Hz、底层10 Hz，安全模块拥有最终否决权。', 'ListNumber')

p('十、核心对比与消融实验', 'Heading1')
table([
    ['实验组', '语义输入', '语义一致性奖励', '目的'],
    ['第二章基线', '无', '无', '评估原策略性能'],
    ['仅语义输入', 'Qwen预测语义', '无', '验证RL是否会忽略单纯拼接的语义'],
    ['专家语义', 'Oracle伪语义', '有', '估计高层语义的理论效果上限'],
    ['第三章方法', 'Qwen预测语义', '有', '验证最终快慢协同方案'],
    ['错误/随机语义', '扰动语义', '有', '验证性能提升是否依赖正确语义'],
])
p('高层模型指标：maneuver与speed_mode的Accuracy、Macro-F1、各类别召回率、混淆矩阵、JSON合法率和推理延迟。')
p('闭环驾驶指标：平均回报、碰撞率、越界率、成功率、安全成本、平均速度、动作平滑性、语义完成率、高层建议被安全门控否决的比例。')

p('十一、CNN基线与大模型必要性', 'Heading1')
p('单张规则化BEV到固定类别本质上也可以由CNN完成，因此建议将轻量CNN作为高层预测基线，而不是回避这一问题。CNN和Qwen使用相同输入、标签和输出类别，比较预测准确率、推理代价和最终闭环性能。')
p('大模型的合理性主要来自：更大范围视觉场景的高层抽象能力、专家先验迁移能力，以及未来扩展导航指令、用户偏好和开放语义的潜力。如果Qwen仅重复底层307维状态且不带来额外信息，RL可能忽略它，必须通过消融实验诚实验证。')

p('十二、主要风险与应对措施', 'Heading1')
p('风险1：高层语义与307维状态重复。应让BEV覆盖更大范围，并选择需要场景关系理解的复杂场景。', 'ListBullet')
p('风险2：训练时专家语义、部署时预测语义存在分布差异。采用专家/预测/扰动语义混合训练。', 'ListBullet')
p('风险3：错误语义诱导危险行为。使用可行性门控、小权重一致性奖励和安全否决机制。', 'ListBullet')
p('风险4：语义类别严重不平衡，模型长期输出keep_lane。应进行场景定向采集、类别重采样和Macro-F1评估。', 'ListBullet')
p('风险5：仅凭当前BEV对动态趋势判断不足。第一版先验证可行性；如预测性能受限，再将历史轨迹或速度箭头作为后续消融扩展，而不是一开始增加复杂度。', 'ListBullet')
p('风险6：语义奖励本身带来提升，无法证明大模型贡献。必须同时比较专家语义、Qwen语义、无语义奖励和随机语义。', 'ListBullet')

p('十三、第三章预期创新点', 'Heading1')
p('1. 基于专家未来短期轨迹的结构化驾驶语义自动构建。', 'ListNumber')
p('2. 基于大范围语义BEV的视觉大模型短期高层子目标预测。', 'ListNumber')
p('3. 低频高层语义与高频连续控制策略的快慢协同机制。', 'ListNumber')
p('4. 带可行性门控的横向与纵向语义一致性奖励。', 'ListNumber')
p('5. 基于第二章策略初始化和残差语义适配的渐进式训练方法。', 'ListNumber')

p('十四、最终方案一句话总结', 'Heading1')
p('利用CARLA专家未来轨迹生成结构化高层语义监督，训练视觉大模型从当前大范围语义BEV中动态预测未来短期驾驶子目标；随后冻结大模型，将其低频语义输出作为条件输入提供给高频强化学习策略，并通过安全门控的语义一致性奖励，使底层策略在保持实时安全否决能力的前提下学习如何响应高层指导。', None, True)

# OOXML helpers
NS='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
def run_xml(text, bold=False):
    props = '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="宋体"/><w:sz w:val="22"/><w:szCs w:val="22"/>'
    if bold: props += '<w:b/>'
    props += '</w:rPr>'
    return f'<w:r>{props}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'

def para_xml(text, style=None, bold=False, align=None):
    ppr=[]
    if style: ppr.append(f'<w:pStyle w:val="{style}"/>')
    if align: ppr.append(f'<w:jc w:val="{align}"/>')
    if style in ('ListBullet','ListNumber'):
        numid = '1' if style=='ListBullet' else '2'
        ppr.append(f'<w:numPr><w:ilvl w:val="0"/><w:numId w:val="{numid}"/></w:numPr>')
    return '<w:p><w:pPr>'+''.join(ppr)+'</w:pPr>'+run_xml(text,bold)+'</w:p>'

def table_xml(rows, widths=None):
    cols=len(rows[0]); widths=widths or [3000]*cols
    s='<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="0" w:type="auto"/></w:tblPr><w:tblGrid>'
    for w in widths: s+=f'<w:gridCol w:w="{w}"/>'
    s+='</w:tblGrid>'
    for ri,row in enumerate(rows):
        s+='<w:tr>'
        for ci,cell in enumerate(row):
            shade='<w:shd w:fill="D9EAF7"/>' if ri==0 else ''
            s+=f'<w:tc><w:tcPr><w:tcW w:w="{widths[ci]}" w:type="dxa"/>{shade}</w:tcPr>{para_xml(str(cell),None,ri==0)}</w:tc>'
        s+='</w:tr>'
    s+='</w:tbl>'
    return s

body=[]
for item in paras:
    if item[0]=='p': body.append(para_xml(item[1],item[2],item[3],item[4]))
    else: body.append(table_xml(item[1],item[2]))
body.append('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>')

document=f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="{NS}"><w:body>{''.join(body)}</w:body></w:document>'''
styles=f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="{NS}">
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:pPr><w:spacing w:after="120" w:line="360" w:lineRule="auto"/><w:jc w:val="both"/></w:pPr><w:rPr><w:rFonts w:eastAsia="宋体"/><w:sz w:val="22"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:before="240" w:after="240"/><w:jc w:val="center"/></w:pPr><w:rPr><w:rFonts w:eastAsia="黑体"/><w:b/><w:sz w:val="36"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Subtitle"><w:name w:val="Subtitle"/><w:basedOn w:val="Normal"/><w:pPr><w:jc w:val="center"/><w:spacing w:after="240"/></w:pPr><w:rPr><w:rFonts w:eastAsia="楷体"/><w:sz w:val="26"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="300" w:after="120"/><w:outlineLvl w:val="0"/></w:pPr><w:rPr><w:rFonts w:eastAsia="黑体"/><w:b/><w:sz w:val="30"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="200" w:after="80"/><w:outlineLvl w:val="1"/></w:pPr><w:rPr><w:rFonts w:eastAsia="黑体"/><w:b/><w:sz w:val="25"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="ListBullet"><w:name w:val="List Bullet"/><w:basedOn w:val="Normal"/></w:style>
<w:style w:type="paragraph" w:styleId="ListNumber"><w:name w:val="List Number"/><w:basedOn w:val="Normal"/></w:style>
<w:style w:type="table" w:styleId="TableGrid"><w:name w:val="Table Grid"/><w:tblPr><w:tblBorders><w:top w:val="single" w:sz="4" w:color="808080"/><w:left w:val="single" w:sz="4" w:color="808080"/><w:bottom w:val="single" w:sz="4" w:color="808080"/><w:right w:val="single" w:sz="4" w:color="808080"/><w:insideH w:val="single" w:sz="4" w:color="B0B0B0"/><w:insideV w:val="single" w:sz="4" w:color="B0B0B0"/></w:tblBorders></w:tblPr></w:style>
</w:styles>'''
numbering=f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:numbering xmlns:w="{NS}">
<w:abstractNum w:abstractNumId="0"><w:multiLevelType w:val="singleLevel"/><w:lvl w:ilvl="0"><w:numFmt w:val="bullet"/><w:lvlText w:val="•"/><w:lvlJc w:val="left"/><w:pPr><w:tabs><w:tab w:val="num" w:pos="720"/></w:tabs><w:ind w:left="720" w:hanging="360"/></w:pPr></w:lvl></w:abstractNum>
<w:abstractNum w:abstractNumId="1"><w:multiLevelType w:val="singleLevel"/><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/><w:lvlJc w:val="left"/><w:pPr><w:tabs><w:tab w:val="num" w:pos="720"/></w:tabs><w:ind w:left="720" w:hanging="360"/></w:pPr></w:lvl></w:abstractNum>
<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num><w:num w:numId="2"><w:abstractNumId w:val="1"/></w:num></w:numbering>'''
content_types='''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/><Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/><Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/><Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/></Types>'''
rels='''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/><Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/></Relationships>'''
word_rels='''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/></Relationships>'''
now='2026-12-07T00:00:00Z'
core=f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>第三章高层语义指导强化学习方案总结</dc:title><dc:creator>Codex</dc:creator><dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created><dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified></cp:coreProperties>'''
app='''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"><Application>Microsoft Office Word</Application></Properties>'''
with ZipFile(out,'w',ZIP_DEFLATED) as z:
    z.writestr('[Content_Types].xml',content_types)
    z.writestr('_rels/.rels',rels)
    z.writestr('word/document.xml',document)
    z.writestr('word/styles.xml',styles)
    z.writestr('word/numbering.xml',numbering)
    z.writestr('word/_rels/document.xml.rels',word_rels)
    z.writestr('docProps/core.xml',core)
    z.writestr('docProps/app.xml',app)
print(out.resolve())
print(out.stat().st_size)
