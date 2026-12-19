from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pathlib import Path

OUT = Path(r'D:\硕士毕业论文\论文攥写\第一章_核心算法_表征增强离线DiffusionQL.docx')
OUT.parent.mkdir(parents=True, exist_ok=True)

doc = Document()
sec = doc.sections[0]
sec.page_width = Cm(21.0); sec.page_height = Cm(29.7)
sec.top_margin = Cm(2.85); sec.bottom_margin = Cm(1.8)
sec.left_margin = Cm(2.85); sec.right_margin = Cm(2.85)

styles = doc.styles
normal = styles['Normal']
normal.font.name = '宋体'; normal._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体'); normal.font.size = Pt(10.5)
normal.paragraph_format.first_line_indent = Cm(0.74)
normal.paragraph_format.line_spacing = 1.5
normal.paragraph_format.space_after = Pt(0)
for name,size in [('Heading 1',16),('Heading 2',14),('Heading 3',12)]:
    st=styles[name]; st.font.name='黑体'; st._element.rPr.rFonts.set(qn('w:eastAsia'),'黑体'); st.font.size=Pt(size); st.font.bold=True
    st.paragraph_format.space_before=Pt(12 if name=='Heading 1' else 8); st.paragraph_format.space_after=Pt(6); st.paragraph_format.keep_with_next=True

# Helper functions
def set_run_font(run, font='宋体', size=10.5, bold=False, italic=False):
    run.font.name=font; run._element.rPr.rFonts.set(qn('w:eastAsia'),font); run.font.size=Pt(size); run.bold=bold; run.italic=italic

def add_para(text='', style='Normal', indent=True, align=None, bold_prefix=None):
    p=doc.add_paragraph(style=style)
    if align is not None: p.alignment=align
    if style=='Normal' and not indent: p.paragraph_format.first_line_indent = Cm(0)
    if bold_prefix and text.startswith(bold_prefix):
        r=p.add_run(bold_prefix); set_run_font(r,bold=True)
        r2=p.add_run(text[len(bold_prefix):]); set_run_font(r2)
    else:
        r=p.add_run(text); set_run_font(r, font='黑体' if style.startswith('Heading') else '宋体', size=16 if style=='Heading 1' else 14 if style=='Heading 2' else 12 if style=='Heading 3' else 10.5, bold=style.startswith('Heading'))
    return p

def h1(t): return add_para(t,'Heading 1',False)
def h2(t): return add_para(t,'Heading 2',False)
def h3(t): return add_para(t,'Heading 3',False)
def body(t): return add_para(t,'Normal',True)
def note(t):
    p=doc.add_paragraph(); p.paragraph_format.left_indent=Cm(0.8); p.paragraph_format.right_indent=Cm(0.8); p.paragraph_format.space_before=Pt(4); p.paragraph_format.space_after=Pt(4); p.paragraph_format.line_spacing=1.25
    r=p.add_run(t); set_run_font(r,font='楷体',size=10.5); return p

def placeholder(title, desc, height=3.2):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before=Pt(8); p.paragraph_format.space_after=Pt(3)
    p.paragraph_format.keep_with_next=True
    r=p.add_run('【图占位：'+title+'】'); set_run_font(r,font='黑体',size=11,bold=True)
    q=doc.add_paragraph(); q.alignment=WD_ALIGN_PARAGRAPH.CENTER; q.paragraph_format.left_indent=Cm(1.0); q.paragraph_format.right_indent=Cm(1.0); q.paragraph_format.line_spacing=1.15
    r=q.add_run('建议插入内容：'+desc+'\n（当前暂留空白，后续替换为正式矢量图）'); set_run_font(r,font='楷体',size=10.5)
    # border/shading
    pPr=q._p.get_or_add_pPr(); shd=OxmlElement('w:shd'); shd.set(qn('w:fill'),'F2F2F2'); pPr.append(shd)
    cap=doc.add_paragraph(); cap.alignment=WD_ALIGN_PARAGRAPH.CENTER; cap.paragraph_format.space_after=Pt(8)
    r=cap.add_run('图1-'+str(len([x for x in doc.paragraphs if '【图占位' in x.text]))+' '+title); set_run_font(r,font='宋体',size=10.5)

def table(headers, rows, caption):
    t=doc.add_table(rows=1, cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.style='Table Grid'
    for i,x in enumerate(headers):
        cell=t.rows[0].cells[i]; cell.text=x; cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for p in cell.paragraphs:
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs: set_run_font(r,font='黑体',size=9.5,bold=True)
    for row in rows:
        cells=t.add_row().cells
        for i,x in enumerate(row):
            cells[i].text=str(x); cells[i].vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for p in cells[i].paragraphs:
                p.alignment=WD_ALIGN_PARAGRAPH.CENTER
                for r in p.runs: set_run_font(r,font='宋体',size=9)
    cap=doc.add_paragraph(); cap.alignment=WD_ALIGN_PARAGRAPH.CENTER; cap.paragraph_format.space_after=Pt(8)
    r=cap.add_run(caption); set_run_font(r,font='宋体',size=10.5)

# header/footer
for section in doc.sections:
    header=section.header.paragraphs[0]; header.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=header.add_run('第一章  表征增强的离线 Diffusion Q-Learning'); set_run_font(r,font='宋体',size=9)
    footer=section.footer.paragraphs[0]; footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    fld=OxmlElement('w:fldSimple'); fld.set(qn('w:instr'),'PAGE'); footer._p.append(fld)

# Title
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before=Pt(20); p.paragraph_format.space_after=Pt(20)
r=p.add_run('第一章  表征增强的离线 Diffusion Q-Learning 驾驶策略学习方法'); set_run_font(r,font='黑体',size=18,bold=True)
add_para('本章内容定位：理论/算法类研究章节初稿', 'Normal', False, WD_ALIGN_PARAGRAPH.CENTER)
note('说明：本文档按照理工科硕士学位论文的“问题提出—理论基础—方法设计—算法流程—实验协议—局限性分析—本章小结”逻辑组织。正文中的文献编号采用占位形式，正式定稿时请按照论文总参考文献表统一替换。图占位处已明确建议插图内容。')

h1('1.1 本章概述')
body('自动驾驶车辆需要在连续变化的交通环境中完成感知、状态理解、动作生成与安全控制，其决策过程具有明显的时序性、连续性和安全关键特征。强化学习能够通过状态、动作、奖励和状态转移之间的交互关系学习序列决策策略，因此被广泛用于自动驾驶控制、跟车、换道和路径跟踪等任务。然而，传统强化学习通常依赖与环境进行大量在线交互，训练过程中不可避免地会产生试错行为。对于仿真环境而言，这种试错可以通过增加计算资源进行缓解；对于真实车辆而言，错误的加速、制动或转向可能直接导致碰撞，因而在线探索成本和安全风险都较高。')
body('离线强化学习为上述问题提供了新的解决路径。离线强化学习不要求智能体在训练阶段持续访问环境，而是利用预先采集的固定数据集学习策略。对于自动驾驶任务，固定数据可以来自专家驾驶、规则控制器、自动驾驶软件栈或历史运行日志。该训练方式能够减少真实车辆交互次数，并允许研究者在训练前对数据进行清洗、筛选和安全审查。但是，由于训练数据的状态—动作分布受到行为策略限制，学习到的策略可能访问数据集中缺少的状态—动作区域，进而造成价值估计偏差和策略退化。因此，如何在利用离线数据中的有效信息与抑制分布外动作之间取得平衡，是离线自动驾驶策略学习的关键问题。')
body('本章围绕结构化驾驶状态下的离线连续控制展开研究。首先，选择具有行为分布建模和价值引导能力的 Diffusion Q-Learning 作为基础策略学习框架；其次，针对原始结构化状态存在尺度差异、冗余信息和时序结构利用不足的问题，引入基于时序对比学习的状态表征模块；最后，利用潜在状态空间的稀疏性构造混合优先采样机制，使训练过程适度关注离线数据中的稀有状态和状态边界。需要强调的是，本章的主要创新不在于重新提出 Diffusion Q-Learning，而在于研究状态表征增强与表征引导采样如何改善离线驾驶策略学习。')
placeholder('本章方法总体框架', '展示离线数据、时序状态表征、Diffusion policy、双Q Critic、优先采样和CARLA闭环评测之间的关系。建议采用从左到右的模块化框图。')

h1('1.2 问题定义与研究挑战')
h2('1.2.1 自动驾驶离线控制问题定义')
body('将自动驾驶控制任务建模为连续动作马尔可夫决策过程（Markov Decision Process，MDP），记为 M=(S,A,P,r,γ)。其中，S表示车辆及其环境状态空间，A表示连续控制动作空间，P(s′|s,a)表示环境状态转移概率，r(s,a)表示即时奖励，γ∈[0,1)表示折扣因子。给定时刻t的状态s_t，策略π根据当前状态生成动作a_t，车辆与环境交互后获得奖励r_t并转移到下一状态s_{t+1}。策略目标是最大化折扣累计回报：')
body('J(π)=E_π[Σ_{t=0}^{T-1} γ^t r(s_t,a_t)]。在本研究中，动作向量由油门、转向和制动构成，即 a_t=[a_t^throttle,a_t^steer,a_t^brake]。状态采用项目中的结构化驾驶状态，包括自车运动状态、车道信息、激光雷达特征、邻近车辆信息及局部路径点等，原始状态维度为307。')
body('与普通控制任务相比，自动驾驶还应显式考虑安全代价。本文将碰撞、越出道路边界以及其他危险行为对应的代价记为c_t，并在评测阶段同时统计累计奖励、累计安全代价、碰撞率、越道率和有效运行步数。这样可以避免只追求速度或任务进度而忽略安全性。')
table(['符号','含义','本文设置或说明'],[['s_t','当前结构化驾驶状态','307维'],['a_t','连续控制动作','油门、转向、制动'],['r_t','即时奖励','由CARLA环境计算'],['c_t','安全代价','碰撞、越道等安全事件'],['π(a|s)','策略分布','Diffusion条件策略'],['Q(s,a)','动作价值函数','双Q网络的较小值用于评价']], '表1-1  本章主要符号及含义')
h2('1.2.2 离线强化学习的外推误差')
body('离线强化学习的训练数据集可表示为 D={(s_i,a_i,r_i,s_i′,d_i)}_{i=1}^N，其中数据由某一行为策略π_β采集。由于训练阶段不能主动从环境获得新数据，策略和价值网络的有效学习范围受到D的覆盖范围限制。当策略在状态s下生成了数据集中很少出现甚至从未出现的动作a时，Critic只能依赖函数逼近器对该动作进行外推估计。若估计误差导致该动作的Q值被高估，Actor将进一步偏向该动作，由此形成“错误高Q值—策略偏移—更多错误估计”的闭环。')
body('外推误差是自动驾驶离线强化学习中的重要风险来源。行为策略采集的数据通常覆盖大量常规跟车和道路保持状态，但对少见的紧急制动、复杂交互和状态边界覆盖不足。若直接依赖价值函数在低覆盖区域进行自由优化，策略可能产生具有较高预测价值但缺乏数据支持的动作。另一方面，如果完全禁止策略偏离行为数据，又可能使策略过于保守，无法利用数据中潜在的高价值动作。因此，合理的方法应当在行为分布约束与价值优化之间取得折中。')
placeholder('离线强化学习外推误差示意图', '绘制行为策略数据分布、数据支持区域、OOD动作和错误高Q值反馈回路。建议使用二维状态—动作平面示意。')
h2('1.2.3 相似状态与不同决策的条件歧义')
body('自动驾驶数据中还可能出现局部观测相似而动作不同的情况。例如，在缺少导航目标、交通灯状态或历史轨迹时，两个局部观测可能都表现为“前方道路和车辆距离相近”，但一个样本对应左转，另一个样本对应直行。此时若将状态直接映射为唯一确定性动作，模型可能在相反动作之间进行平均，得到一个既不代表左转也不代表直行的中间动作。')
body('需要指出的是，动作分布建模不能代替状态信息补全。如果不同决策的差异来自未被当前状态编码的导航意图或历史信息，那么任何策略模型都难以仅凭不完整状态确定正确动作。因而，本章将 Diffusion-QL 的分布建模能力视为一种基础能力，而不是对不可辨识问题的完全解决方案；后续章节将通过引入高层语义条件进一步补充状态中缺失的任务意图。')

h1('1.3 离线连续控制基础算法')
h2('1.3.1 行为克隆与其局限')
body('行为克隆（Behavior Cloning，BC）将离线数据中的动作视为监督标签，通过最小化预测动作与数据动作之间的差异训练策略。对于确定性策略，其基本目标可写为 L_BC=E_{(s,a)∼D}[||π_θ(s)-a||²]。BC实现简单、训练稳定，且由于始终拟合数据动作，通常不容易产生大幅度的动作分布外偏移，因此适合作为基础基线。')
body('然而，BC没有显式利用长期回报信息。当一个状态下存在多个可行动作时，BC主要学习数据中的条件平均或条件分布，无法判断不同动作对后续状态和安全性的影响。此外，训练时输入是专家轨迹状态，推理时输入则由模型自己的动作逐步产生，微小误差可能使车辆进入训练分布之外，从而产生误差累积。基于上述原因，本章保留BC作为比较基线，但不将其作为完整的离线强化学习方法。')
h2('1.3.2 SAC与固定离线数据的适配问题')
body('Soft Actor-Critic（SAC）是一类经典的最大熵连续控制算法，通常通过在线交互收集新数据，并使用熵正则化鼓励策略探索。SAC在在线环境中具有较强的样本利用率和稳定性，但普通SAC直接用于固定离线数据时，Actor可能产生数据集中未覆盖的动作，Critic则需要对这些动作进行外推评价。为了将SAC用于离线场景，通常需要额外加入保守价值估计、行为策略约束或优势加权机制。此时算法已不再是原始SAC，而是其离线变体。')
body('因此，本章不把普通SAC作为核心基础算法，并不是因为SAC不适合连续控制，而是因为本章的训练设定是固定离线数据、无训练期在线交互。SAC可以作为后续扩展实验的外部比较方法，但需要明确其在线版本与离线版本的差异，避免不公平比较。')
h2('1.3.3 Diffusion-QL的选择依据')
body('Diffusion-QL将条件扩散策略与Q函数引导结合起来。一方面，扩散策略学习离线数据中的条件动作分布，为策略提供行为先验；另一方面，Q函数评价生成动作的长期价值，并通过策略优化使动作向高价值方向移动。其基本思想可以概括为：在数据支持的行为分布附近寻找具有更高价值的连续控制动作。')
body('选择Diffusion-QL作为本章基础算法主要有四点原因。第一，自动驾驶控制动作是连续变量，扩散模型可以直接对连续动作进行条件生成。第二，离线数据来自特定行为策略，扩散策略能够保留数据中的动作分布先验。第三，Q-guidance使方法不局限于机械模仿，而能够利用长期价值进行策略改进。第四，该框架能够自然接入状态编码器和经验采样器，适合用于研究状态表征与样本覆盖机制。')
body('需要强调的是，Diffusion-QL并不天然消除外推误差，也不保证在所有数据集上优于SAC或BC。本文选择它是因为它为固定离线数据下的连续驾驶策略学习提供了较合适的基础接口；本章的主要工作是进一步改善其状态表示和离线样本利用方式。')

h1('1.4 Diffusion-QL策略学习机制')
h2('1.4.1 条件扩散策略的前向过程')
body('设离线数据中的动作向量为a_0，扩散过程逐步向其加入高斯噪声。在第k个扩散步，带噪动作可表示为：')
add_para('a_k = √(ᾱ_k)a_0 + √(1−ᾱ_k)ε,  ε∼N(0,I)。', 'Normal', False, WD_ALIGN_PARAGRAPH.CENTER)
body('其中ᾱ_k表示前k步噪声调度的累积系数。当k逐渐增大时，a_k逐渐失去原始动作信息并接近高斯噪声。策略网络接收带噪动作a_k、扩散步索引k以及驾驶状态s，预测加入的噪声或原始动作。本文采用噪声预测形式，扩散训练损失为：')
add_para('L_diff(θ)=E_{(s,a)∼D,k,ε}[||ε−ε_θ(a_k,k,s)||²]。', 'Normal', False, WD_ALIGN_PARAGRAPH.CENTER)
body('与直接最小化预测动作和标签动作的均方误差不同，扩散训练在多个噪声尺度上学习条件去噪过程。若同一条件状态下存在多个具有足够数据支持的动作模式，扩散模型理论上可以通过条件分布保留这些模式，而不是必然将它们压缩为单一平均动作。')
placeholder('扩散策略前向加噪与反向去噪过程', '展示真实动作a0经过多个噪声步骤变为ak，再由条件去噪网络逐步恢复动作的流程。')
h2('1.4.2 反向去噪与动作生成')
body('推理阶段从随机噪声a_K开始，在状态s条件下逐步执行反向去噪，最终生成动作样本a_0。记反向策略为p_θ(a_{k−1}|a_k,s)，则完整动作策略可以理解为多个反向条件分布的乘积。每次采样都可能由于初始噪声不同而得到略有差异的动作，这为表达连续动作分布提供了随机性来源。')
body('对于行为克隆版本，生成一个状态对应的动作后直接执行；对于Diffusion-QL版本，则进一步生成多个候选动作并利用Critic评价。需要说明的是，扩散模型能够提供多候选动作并不意味着它可以凭空判断任务目标。如果输入状态没有包含区分不同决策所需的信息，模型仍可能在多个模式之间产生不确定性。')
h2('1.4.3 Q函数引导的策略更新')
body('Diffusion-QL使用双Q网络缓解单一价值估计的过高偏差。对于状态动作对(s,a)，两个Q网络分别输出Q_1(s,a)和Q_2(s,a)，训练目标采用其较小值构造保守的目标价值。Critic损失可写为：')
add_para('L_Q = E[(Q_1(s,a)−y)² + (Q_2(s,a)−y)²]， y=r+γ(1−d)min_j Q_j^target(s′,a′)。', 'Normal', False, WD_ALIGN_PARAGRAPH.CENTER)
body('其中d表示终止标记，a′由目标扩散策略生成。Actor部分同时包含扩散行为损失和Q引导损失：')
add_para('L_actor = L_diff + ηL_Q-guidance。', 'Normal', False, WD_ALIGN_PARAGRAPH.CENTER)
body('在实现中，Q引导损失通过最大化当前策略生成动作的Q值实现，并使用Q值尺度进行归一化以避免不同训练阶段的数值范围变化过大。这样，扩散策略不会完全脱离离线数据分布，而是在行为先验基础上寻找价值更高的动作。')
h2('1.4.4 多候选动作的价值选择')
body('对于给定状态s，当前实现首先将该状态复制K次，使用扩散策略独立采样K个候选动作。本文代码中K设置为50。随后，双Q Critic对每个候选动作进行评价，并取两个Q值中的较小值作为候选动作价值：')
add_para('a_i∼π_diff(·|s),  i=1,…,K；  q_i=min(Q_1(s,a_i),Q_2(s,a_i))。', 'Normal', False, WD_ALIGN_PARAGRAPH.CENTER)
body('最终按照softmax后的价值概率选择动作，即P(a_i|s)=exp(q_i/τ)/Σ_j exp(q_j/τ)。因此，动作选择不是简单地取扩散样本的平均值，也不是完全随机地选择某个峰，而是由“扩散策略生成候选动作、Critic进行价值筛选”共同决定。若多个动作价值相近，则仍可能保留一定随机性；若某个动作的Q值明显更高，则该动作被选中的概率增加。')
placeholder('多候选动作的Q值筛选过程', '画出一个状态生成50个候选动作，经双Q网络评价后按照softmax价值概率选择最终动作的流程图。')

h1('1.5 表征增强与优先采样方法')
h2('1.5.1 时序对比状态表征')
body('原始结构化状态包含多种物理量和环境描述，特征之间的尺度、统计分布和语义作用差异较大。直接将所有变量拼接输入策略网络虽然保留了完整信息，但网络需要自行学习变量之间的时序关系和相似场景结构。为此，本章在离线训练前使用时序对比学习训练状态编码器f_φ。')
body('对于样本s_i，将同一轨迹中时间邻近窗口内的状态作为正样本，将其他轨迹或时间距离较远的状态作为负样本。编码器输出归一化潜在表示z_i=f_φ(s_i)/||f_φ(s_i)||。采用InfoNCE形式的对比损失：')
add_para('L_con = −log [ exp(sim(z_i,z_i+)/T) / Σ_j exp(sim(z_i,z_j)/T) ]。', 'Normal', False, WD_ALIGN_PARAGRAPH.CENTER)
body('其中sim(·,·)表示余弦相似度，T为温度系数。时间邻近状态通常具有连续的驾驶语义，例如车辆速度、道路位置和周围交通状态变化相对平滑，因此将其拉近有助于编码局部驾驶状态转移结构。编码器训练完成后，在离线RL阶段保持其参数冻结，以减少策略训练对表示空间的破坏。')
table(['项目','设置'],[['原始状态维度','307'],['潜在表征维度','64'],['对比学习温度','0.07'],['时间邻近窗口','5'],['表示训练轮数','5（当前正式配置）'],['离线数据规模','约111万条转移']], '表1-2  状态表征学习的主要设置')
h2('1.5.2 原始状态与潜在状态联合输入')
body('本章不直接用64维潜在变量替换307维原始状态，而是采用联合输入策略。首先对原始状态进行逐维归一化，再将归一化原始状态与冻结编码器输出的64维潜在表征拼接：')
add_para('s_aug=[Normalize(s_raw), f_φ(s_raw)]∈R^371。', 'Normal', False, WD_ALIGN_PARAGRAPH.CENTER)
body('保留原始状态的原因是避免潜在表示在训练早期丢失对精确控制有用的局部变量；增加潜在表示的原因是为Actor和Critic提供经过时序学习的状态结构信息。在Encoder-only和Full模型中，Actor和Critic均使用同一增强状态，保证动作生成和价值评价建立在一致的状态空间上。')
body('需要指出，当前实现属于“表征增强”而不是“状态压缩”。原始状态维度由307增加到371，因此论文中不宜将其称为紧凑状态表示。更准确的表述是“原始状态—潜在状态联合表示”或“表征增强状态输入”。')
placeholder('原始状态—潜在状态联合输入结构', '展示307维归一化原始状态与64维冻结潜在表征拼接后分别输入Diffusion Actor和双Q Critic。')
h2('1.5.3 基于潜在空间稀疏度的优先采样')
body('离线数据中常见状态占比较高，稀有状态、状态边界和少见转移可能仅占少量样本。均匀采样虽然能够保持数据分布稳定，但可能使训练过程长期集中于高频常规状态。为增加稀有状态的训练机会，本章在潜在空间中使用k近邻距离构造样本稀疏度分数。对于样本z_i，记其与k个邻近样本的平均距离为d_i，并将其归一化得到priority score p_i。一般而言，局部邻居距离越大，表示该样本在潜在空间越稀疏。')
body('采样概率采用幂函数变换，并与均匀分布混合：')
add_para('P(i) = λ/N + (1−λ)·[(p_i+ε)^α / Σ_j(p_j+ε)^α]。', 'Normal', False, WD_ALIGN_PARAGRAPH.CENTER)
body('其中λ为均匀采样比例，α为优先级幂指数，ε用于避免数值退化。当前实现采用均匀采样与优先采样的混合策略，而不是完全按照稀疏度采样。这样既能增加少见状态的出现频率，又能避免少数高分样本垄断训练批次。训练初期先使用均匀采样进行预热，随后启用混合优先采样。')
body('这里需要严格区分“稀疏度”与“安全风险”。当前priority由潜在空间的k近邻稀疏度确定，并未直接使用碰撞标签、代价标签或TD误差。因此，论文中应称为“表征稀疏度优先采样”或“稀有状态优先采样”，不能直接称其为安全风险采样。只有在后续验证稀疏度与高安全代价之间具有稳定相关性后，才可以进一步讨论其风险感知意义。')
placeholder('表征空间稀疏度与混合优先采样', '左侧展示潜在空间中密集样本和稀疏样本，右侧展示uniform与priority混合后的采样概率。')
h2('1.5.4 方法整体训练流程')
body('本章方法的训练流程分为三个阶段。第一阶段，从离线HDF5数据中读取结构化状态，计算逐维均值和标准差，并训练时序对比编码器。第二阶段，使用训练完成的编码器为所有离线状态计算潜在表示，并据此生成稀疏度priority score。第三阶段，将原始状态与潜在状态拼接后训练Diffusion-QL；Encoder-only使用均匀采样，Full在预热阶段后使用均匀—优先混合采样。')
body('在推理阶段，输入当前CARLA状态，按照与训练一致的归一化流程获得原始状态，并通过冻结编码器计算潜在表示。Diffusion策略生成多个动作候选，双Q Critic进行价值评价并选择最终动作。整个推理过程不需要访问离线数据集，也不需要在线更新编码器或Critic。')
add_para('算法1  表征增强离线Diffusion-QL训练流程（伪代码）','Normal',False)
for line in ['输入：离线数据集D，编码器训练参数，Diffusion-QL训练参数；','1) 从D中构造时序邻近正样本与非邻近负样本；','2) 使用对比损失训练状态编码器f_φ；','3) 计算所有状态的潜在表示z_i=f_φ(s_i)；','4) 根据潜在空间k近邻距离计算priority score p_i；','5) 初始化Diffusion Actor、双Q Critic及其目标网络；','6) 对每个训练轮次：','   a. 根据当前模式从均匀或混合优先采样器获取转移批次；','   b. 用目标策略生成下一状态动作并更新双Q Critic；','   c. 使用扩散损失和Q引导损失更新Actor；','   d. 使用软更新更新目标Critic，并按设定更新EMA策略；','7) 输出训练好的Actor、Critic及训练过程记录。']:
    p=doc.add_paragraph(); p.paragraph_format.left_indent=Cm(1.0); p.paragraph_format.first_line_indent=Cm(0); p.paragraph_format.line_spacing=1.2; r=p.add_run(line); set_run_font(r,font='等线',size=10)

h1('1.6 实验设计与评价指标')
h2('1.6.1 数据集与输入状态')
body('本章实验使用项目构建的EasyCarla离线数据集，数据以HDF5格式保存。每条转移包含当前观测、下一观测、动作、奖励和终止标记。当前结构化状态由自车状态、车道信息、LiDAR、邻近车辆和局部路径点组成，动作由油门、转向和制动构成。正式论文应在本节给出数据采集地图、行为策略、交通参与者配置、样本总数和训练验证划分。')
body('为了避免训练和测试条件不一致，实验报告中必须明确背景车辆数量、行人数量、地图加载方式、episode长度、随机种子和评测设备。尤其不能将训练时有背景车辆、测试时无背景车辆的结果笼统称为“复杂交通性能”。若改变交通配置，应将其作为新的实验协议单独报告。')
table(['类别','指标','含义'],[['性能','平均累计奖励','反映任务完成、行驶效率等综合收益'],['安全','平均安全代价','反映碰撞、越界等风险代价'],['安全','碰撞率','发生至少一次碰撞的episode比例'],['安全','越道率','发生越出道路行为的episode比例'],['稳定性','平均步数','策略在episode中有效运行的长度']], '表1-3  CARLA闭环评测指标')
h2('1.6.2 消融实验设计')
body('为验证各组成部分的独立作用，至少设置三组模型。Baseline为不使用状态编码器和优先采样的原始Diffusion-QL；Encoder-only在相同基础算法上加入冻结的时序状态表征，但仍采用均匀采样；Full同时加入状态表征和表征稀疏度混合优先采样。三组模型必须使用相同离线数据、相同训练预算、相同模型规模和相同评测协议。')
table(['模型','原始状态','时序表征','优先采样','作用'],[['Baseline','√','×','×','基础Diffusion-QL'],['Encoder-only','√','√','×','验证状态表征'],['Full','√','√','√','验证完整方法']], '表1-4  第一章消融实验设计')
placeholder('消融实验与评价流程', '展示同一离线数据输入三种模型，再统一进入CARLA评测并输出reward、cost、collision和off-road等指标。')
h2('1.6.3 训练过程指标的解释')
body('训练过程中记录BC Loss、Q-guidance Loss、Critic TD Loss和状态表征损失。状态表征损失用于观察编码器是否收敛；BC Loss反映扩散策略对离线动作分布的拟合程度；Q-guidance Loss反映策略价值引导项的变化；Critic TD Loss反映价值网络对TD目标的拟合误差。需要注意，训练损失不是闭环驾驶性能的等价指标。尤其是Critic TD Loss不要求始终单调下降，其数值还受到奖励尺度、目标网络更新和数据采样分布影响。因此，最终有效性应以独立CARLA闭环指标为主，训练曲线作为机制分析和稳定性补充。')
body('如果保存多个checkpoint，应先划分验证种子和最终测试种子，不能根据最终测试集挑选最优checkpoint。推荐使用训练过程中的验证episode选择checkpoint，再用未参与选择的测试种子进行最终报告。这样可以避免将不同算法的最佳checkpoint与最终checkpoint混用而造成比较偏差。')

h1('1.7 方法讨论与适用边界')
h2('1.7.1 表征增强的作用边界')
body('表征增强能够帮助策略网络识别时序相近和结构相似的驾驶状态，但它不能自动补充数据集中不存在的信息。如果状态中没有导航目标，模型无法仅凭局部观测判断远期左转还是直行；如果没有历史轨迹，模型也难以判断邻近车辆的运动趋势。因此，本章的状态表征主要改善已有结构化状态的组织和利用方式，而不是替代导航模块或高层规划模块。')
h2('1.7.2 优先采样的作用边界')
body('潜在空间稀疏度可以作为样本覆盖不足的近似指标，但稀疏并不必然等于高风险，密集状态也可能包含重要的安全决策。混合采样能够降低这种误判的影响，但仍需通过不同priority策略、优先级幂指数和均匀采样比例进行敏感性分析。若优先采样导致平均奖励下降而安全代价显著下降，应如实报告奖励—安全性权衡，而不能只报告单项最优指标。')
h2('1.7.3 Diffusion策略的多峰能力与限制')
body('扩散策略具有建模条件动作分布的能力，因此在同一状态条件下存在多个可行动作模式时，理论上比单一确定性回归更不容易产生简单的动作平均。然而，这种优势依赖数据中确实存在多个模式，并且输入状态能够区分不同模式。如果数据主要由单一自动驾驶策略采集，动作分布可能接近单峰，此时Diffusion的主要价值更应从行为分布建模和Q引导角度解释，而不应过度宣称多峰决策优势。')
body('此外，当前实现的最终动作选择是“候选动作采样+Q值筛选”，并不是显式的模式分类器或混合专家网络。论文中应将其描述为隐式的多候选动作生成和价值选择机制，而不是显式学习左转、直行、右转三个模式。对于真正由导航意图造成的决策歧义，后续章节仍需引入结构化高层语义作为条件变量。')
placeholder('第一章方法边界与第三章衔接', '展示第一章处理状态表达和离线采样问题，第三章在其基础上增加高层语义条件以解决导航意图缺失和相似场景决策歧义。')

h1('1.8 本章小结')
body('本章针对自动驾驶离线强化学习中的外推误差、状态表达不足和离线样本覆盖不均问题，构建了表征增强的离线Diffusion-QL策略学习框架。首先分析了固定离线数据下行为分布约束与价值优化之间的矛盾，并说明了选择Diffusion-QL作为基础算法的原因：该方法能够学习离线动作分布，同时利用Q函数进行价值引导，适合连续驾驶控制。随后介绍了条件扩散策略的训练与采样机制，说明了其如何在多个动作模式之间进行候选生成，并通过双Q Critic进行价值筛选。')
body('在此基础上，本章引入时序对比状态表征模块，将原始307维结构化状态与64维冻结潜在表征拼接，形成联合状态输入；同时基于潜在空间k近邻稀疏度构造混合优先采样机制，提高稀有状态和状态边界样本的训练机会。最后给出了Baseline、Encoder-only和Full三组消融实验设计，以及奖励、安全代价、碰撞率、越道率和平均步数等闭环评价指标。')
body('本章方法的适用边界也得到明确：Diffusion-QL不能自动解决输入状态缺失导致的决策歧义，潜在空间稀疏度也不能直接等同于安全风险。后续章节将在不推翻本章底层策略的基础上，引入高层语义条件，为相似局部场景提供导航和任务意图信息，从而进一步研究高层指导与底层连续控制的协同机制。')

h1('1.7.4 训练稳定性与实现一致性')
body('离线驾驶策略的训练稳定性不仅取决于优化器和网络结构，还取决于数据预处理、动作边界、目标网络更新和推理阶段采样之间的一致性。训练状态与测试状态必须使用相同的特征顺序、归一化均值和标准差。对于油门、制动和转向等具有不同物理范围的动作，也需要在数据读取、扩散训练和环境执行之间保持一致的归一化与反归一化关系。若上述环节不一致，即使训练损失下降，闭环控制仍可能出现速度衰减、动作饱和或方向偏移。')
body('本章实现中，状态编码器在离线训练开始前完成训练，并在策略训练阶段冻结。这样做有两个好处：一是保证优先级分数所依据的潜在空间不会随着策略训练不断漂移；二是使Baseline、Encoder-only和Full之间的比较更容易归因。对于Full模型，优先采样在预热阶段之后启用，预热阶段仍保持均匀采样，以避免价值网络尚未稳定时过早集中于少数稀疏样本。')
body('目标Critic采用软更新方式获得，更新系数τ控制当前网络向目标网络的跟随速度。扩散策略还可以使用指数滑动平均模型进行推理，以降低单次梯度更新带来的参数震荡。训练日志需要同时保存每个训练轮次的BC Loss、Q-guidance Loss和Critic TD Loss，并保存训练配置、随机种子、数据路径和checkpoint编号，从而保证实验结果可以复现。')
h2('1.7.5 计算复杂度与工程可实现性')
body('状态表征阶段需要对离线数据进行一次编码，并在潜在空间中计算近邻距离。若直接采用全量两两距离，计算复杂度会随样本数量平方增长，因此实际实现应使用分块计算、近似近邻搜索或可控的k近邻算法。优先级分数只需在训练前预计算一次，后续训练阶段主要开销是根据概率分布采样索引，因此不会在每个梯度更新中重复计算潜在空间距离。')
body('Diffusion策略的训练和推理开销高于单次前馈的确定性Actor。训练阶段需要在随机扩散时间步上进行去噪预测；推理阶段需要执行多步反向去噪，并在当前实现中为一个状态生成50个候选动作后计算其Q值。候选数量K越大，动作搜索的覆盖范围通常越充分，但推理计算开销也越高。因此，K应视实时性要求和控制频率进行权衡。自动驾驶系统中可以采用低频策略决策与高频控制执行的分层方式，以降低扩散策略对每个控制周期的计算压力。')
table(['模块','离线训练阶段','闭环推理阶段'],[['状态归一化','使用固定数据集统计量','复用训练统计量'],['状态编码器','训练后冻结','前向计算潜在表征'],['优先级分数','训练前预计算','不参与在线推理'],['扩散策略','更新去噪网络','生成候选动作'],['双Q Critic','更新价值网络','评价候选动作'],['目标网络/EMA','用于稳定训练','通常使用EMA Actor和目标Critic']], '表1-5  训练阶段与推理阶段的模块职责')
h2('1.7.6 预期作用与可证伪假设')
body('为避免将方法描述为不可证伪的“模块堆叠”，本章可以将实验假设明确写出。假设H1：与原始状态直接输入相比，加入时序状态表征能够降低策略对状态变量尺度和局部噪声的敏感性，并改善闭环奖励或安全代价。假设H2：在相同表征输入下，混合优先采样能够提高稀有状态的训练覆盖，并进一步降低碰撞和越道相关代价。假设H3：优先采样的主要收益可能体现在安全性和稳定性，而不一定在所有地图上都表现为平均奖励单调提升。')
body('上述假设意味着结果分析不能只观察Full模型与Baseline之间的差异。应同时比较Baseline与Encoder-only，以判断收益是否来自状态表征；比较Encoder-only与Full，以判断优先采样是否提供额外贡献；分析不同随机种子和地图下奖励、安全代价及方差，以判断方法是普遍提升还是奖励—安全性权衡。若H2未成立，也应保留该结果并讨论潜在原因，例如稀疏度与安全风险不一致、优先级过强或数据中的稀有样本包含噪声。')
placeholder('训练假设与消融分析关系', '用三条链路表示H1对应Baseline→Encoder-only，H2对应Encoder-only→Full，H3对应多地图、多种子下的奖励—安全性分析。')
h2('1.7.7 与后续高层语义决策的接口')
body('本章输出的核心结果是一个能够接收结构化状态并产生连续控制动作的底层策略。后续章节不需要推翻该策略，而可以在其状态输入侧增加高层语义条件。设第一章状态为s_aug，高层语义为z，则第三章可将策略扩展为π(a|s_aug,z)。其中z不直接替代底层动作，也不作为硬编码的控制指令，而是提供导航意图、未来短时行为趋势或场景语义约束。底层Actor仍然负责输出油门、转向和制动，Critic仍然负责评价动作的长期价值。')
body('这一接口也解释了第一章的研究边界。若相似局部状态对应不同的导航目标，单纯依靠Diffusion从相同状态中随机产生多个动作并不能保证选到符合任务目标的模式；高层语义可以为这些模式提供额外条件，使策略从π(a|s)变为π(a|s,z)。因此，第一章解决的是结构化状态表达和离线样本利用问题，后续章节在此基础上进一步研究任务意图条件下的策略决策。')
# References placeholder
h1('本章文献引用与图表待补清单')
for x in ['补充离线强化学习与外推误差的经典文献；','补充Diffusion Policy、Diffusion-QL及相关连续控制研究；','补充行为克隆、SAC、CQL、IQL、TD3+BC和ReBRAC等基线方法；','插入图1-1至图1-6的正式矢量图，并统一图题、字体和编号；','根据最终统一实验协议更新表1-2至表1-4中的数据；','将本章中的占位引用编号替换为论文总参考文献表编号。']:
    p=doc.add_paragraph(style='Normal'); p.paragraph_format.left_indent=Cm(0.74); p.paragraph_format.first_line_indent=Cm(0); r=p.add_run('• '+x); set_run_font(r,font='宋体',size=10.5)

# save
# core properties
props=doc.core_properties; props.title='第一章 表征增强的离线 Diffusion Q-Learning 驾驶策略学习方法'; props.subject='硕士学位论文理论/算法类研究章节初稿'; props.author=''; props.comments='根据华中科技大学理工科硕士学位论文参考模板整理'
doc.save(OUT)
print(OUT)
