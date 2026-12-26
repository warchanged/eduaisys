"""
topic_id → kp_id 完整映射表
映射策略：
  1:1  — topic与某KP高度重合，直接映射
  1:N  — topic跨多个KP（如"从贞观之治到开元盛世"→贞观之治+开元盛世）
  None — topic在我们KP体系中无对应（需在论文中说明为"超出本体系范围"）

relation字段说明：
  exact    — 名称完全或高度重合
  partial  — topic是KP的子集/超集，或多个KP共同覆盖该topic
  split    — 数据集将一个知识点拆为多个topic
  none     — 无KP覆盖（超出本体系，或为跨册综合topic）
"""

# topic_id : {"kp_ids": [...], "relation": "...", "note": "..."}
TOPIC_TO_KP = {

    # ── 七年级上（topic 1-20）────────────────────────────────────────
    1:  {"kp_ids": ["KP_7S1_01_001","KP_7S1_01_002","KP_7S1_01_003"],
         "relation": "partial",
         "note": "中国早期人类代表 = 元谋人+北京人+山顶洞人"},

    2:  {"kp_ids": ["KP_7S1_01_004","KP_7S1_01_005"],
         "relation": "partial",
         "note": "原始农耕生活 = 河姆渡人+半坡遗址"},

    3:  {"kp_ids": ["KP_7S1_01_006","KP_7S1_01_007","KP_7S1_01_008"],
         "relation": "partial",
         "note": "远古的传说 = 良渚古城+炎黄传说+禅让制尧舜禹"},

    4:  {"kp_ids": ["KP_7S1_02_001","KP_7S1_02_002","KP_7S1_02_003","KP_7S1_02_004"],
         "relation": "partial",
         "note": "夏商周的更替 = 夏朝建立+商朝统治+西周建立+西周灭亡"},

    5:  {"kp_ids": ["KP_7S1_02_010"],
         "relation": "exact",
         "note": "青铜器与甲骨文"},

    6:  {"kp_ids": ["KP_7S1_02_005"],
         "relation": "exact",
         "note": "动荡的春秋时期 = 春秋争霸"},

    7:  {"kp_ids": ["KP_7S1_02_006","KP_7S1_02_007"],
         "relation": "partial",
         "note": "战国时期的社会变化 = 战国七雄+商鞅变法"},

    8:  {"kp_ids": ["KP_7S1_02_008","KP_7S1_02_009"],
         "relation": "partial",
         "note": "百家争鸣 = 百家争鸣+孔子与儒家（KP拆分更细）"},

    9:  {"kp_ids": ["KP_7S1_03_001","KP_7S1_03_002","KP_7S1_03_003"],
         "relation": "partial",
         "note": "秦统一中国 = 秦统一六国+中央集权制度+巩固统一措施"},

    10: {"kp_ids": ["KP_7S1_03_004"],
         "relation": "exact",
         "note": "秦末农民大起义"},

    11: {"kp_ids": ["KP_7S1_03_005"],
         "relation": "exact",
         "note": "西汉建立和文景之治"},

    12: {"kp_ids": ["KP_7S1_03_006"],
         "relation": "exact",
         "note": "汉武帝大一统"},

    13: {"kp_ids": ["KP_7S1_03_007"],
         "relation": "exact",
         "note": "东汉的兴衰"},

    14: {"kp_ids": ["KP_7S1_03_008"],
         "relation": "exact",
         "note": "丝绸之路"},

    15: {"kp_ids": ["KP_7S1_03_009"],
         "relation": "exact",
         "note": "两汉科技与文化 = 秦汉科技与文化（含造纸术、张仲景等）"},

    16: {"kp_ids": ["KP_7S1_04_001"],
         "relation": "exact",
         "note": "三国鼎立"},

    17: {"kp_ids": ["KP_7S1_04_002"],
         "relation": "exact",
         "note": "西晋的短暂统一和北方各族内迁"},

    18: {"kp_ids": ["KP_7S1_04_003"],
         "relation": "exact",
         "note": "东晋南朝时期江南地区的开发"},

    19: {"kp_ids": ["KP_7S1_04_004"],
         "relation": "exact",
         "note": "北魏政治和北方民族大交融 = 北魏孝文帝改革"},

    20: {"kp_ids": ["KP_7S1_04_005"],
         "relation": "exact",
         "note": "魏晋南北朝的科技与文化"},

    # ── 七年级下（topic 21-40）───────────────────────────────────────
    21: {"kp_ids": ["KP_7S2_01_001","KP_7S2_01_002"],
         "relation": "partial",
         "note": "隋朝的统一与灭亡 = 隋朝统一+大运河（KP拆分更细）"},

    22: {"kp_ids": ["KP_7S2_01_003","KP_7S2_01_004","KP_7S2_01_005"],
         "relation": "partial",
         "note": "从贞观之治到开元盛世 = 贞观之治+科举制+开元盛世"},

    23: {"kp_ids": ["KP_7S2_01_007","KP_7S2_01_008"],
         "relation": "partial",
         "note": "盛唐气象 = 民族关系与对外交流+隋唐科技与文化"},

    24: {"kp_ids": ["KP_7S2_01_007"],
         "relation": "exact",
         "note": "唐朝的中外文化交流（玄奘鉴真遣唐使）"},

    25: {"kp_ids": ["KP_7S2_01_006"],
         "relation": "exact",
         "note": "安史之乱与唐朝衰亡"},

    26: {"kp_ids": ["KP_7S2_02_001"],
         "relation": "exact",
         "note": "北宋的政治"},

    27: {"kp_ids": ["KP_7S2_02_002"],
         "relation": "exact",
         "note": "辽西夏与北宋并立"},

    28: {"kp_ids": ["KP_7S2_02_003"],
         "relation": "exact",
         "note": "金与南宋的对峙"},

    29: {"kp_ids": ["KP_7S2_02_005"],
         "relation": "exact",
         "note": "宋代经济的发展 = 宋元经济繁荣与商业发展"},

    30: {"kp_ids": ["KP_7S2_02_004"],
         "relation": "partial",
         "note": "蒙古族的兴起与元朝建立 = 元朝的建立与统一"},

    31: {"kp_ids": ["KP_7S2_02_004"],
         "relation": "partial",
         "note": "元朝的统治（行省制度等，归入元朝KP）"},

    32: {"kp_ids": ["KP_7S2_02_005","KP_7S2_02_006"],
         "relation": "partial",
         "note": "宋元时期的都市和文化 = 宋元经济+宋元科技与文化"},

    33: {"kp_ids": ["KP_7S2_02_006"],
         "relation": "partial",
         "note": "宋元时期的科技与中外交通 = 宋元科技与文化（活字印刷指南针等）"},

    34: {"kp_ids": ["KP_7S2_03_001"],
         "relation": "exact",
         "note": "明朝统治 = 明朝的建立与统治"},

    35: {"kp_ids": ["KP_7S2_03_002","KP_7S2_03_003"],
         "relation": "partial",
         "note": "明朝的对外关系 = 郑和下西洋+戚继光抗倭"},

    36: {"kp_ids": ["KP_7S2_03_004"],
         "relation": "partial",
         "note": "明朝的灭亡和清朝的建立（归入清朝KP）"},

    37: {"kp_ids": ["KP_7S2_03_004","KP_7S2_03_005"],
         "relation": "partial",
         "note": "统一多民族国家的巩固和发展 = 清朝建立+边疆治理"},

    38: {"kp_ids": ["KP_7S2_03_006"],
         "relation": "partial",
         "note": "清朝前期社会经济的发展（含闭关锁国背景）"},

    39: {"kp_ids": ["KP_7S2_03_006"],
         "relation": "exact",
         "note": "清朝君主专制的强化 = 军机处+文字狱"},

    40: {"kp_ids": ["KP_7S2_03_007"],
         "relation": "exact",
         "note": "明清时期的科技、建筑与文学艺术 = 明清科技与文化"},

    # ── 八年级上（topic 41-63）───────────────────────────────────────
    41: {"kp_ids": ["KP_8S1_01_001","KP_8S1_01_002"],
         "relation": "partial",
         "note": "鸦片战争 = 鸦片战争+南京条约（KP拆分）"},

    42: {"kp_ids": ["KP_8S1_01_003"],
         "relation": "exact",
         "note": "第二次鸦片战争"},

    43: {"kp_ids": ["KP_8S1_01_004"],
         "relation": "exact",
         "note": "太平天国运动"},

    44: {"kp_ids": ["KP_8S1_02_001"],
         "relation": "exact",
         "note": "洋务运动"},

    45: {"kp_ids": ["KP_8S1_02_002"],
         "relation": "exact",
         "note": "甲午中日战争与马关条约"},

    46: {"kp_ids": ["KP_8S1_02_003"],
         "relation": "exact",
         "note": "戊戌变法"},

    47: {"kp_ids": ["KP_8S1_02_004"],
         "relation": "exact",
         "note": "八国联军侵华战争 = 义和团+辛丑条约"},

    48: {"kp_ids": ["KP_8S1_03_001","KP_8S1_03_002"],
         "relation": "partial",
         "note": "孙中山辛亥革命中华民国 = 辛亥革命+中国同盟会与三民主义"},

    49: {"kp_ids": [],
         "relation": "none",
         "note": "北洋政府的黑暗统治 — 我们KP体系未覆盖，建议补充KP"},

    50: {"kp_ids": [],
         "relation": "none",
         "note": "新文化运动 — 我们KP体系未覆盖，建议补充KP"},

    51: {"kp_ids": ["KP_8S1_04_001"],
         "relation": "exact",
         "note": "五四运动"},

    52: {"kp_ids": ["KP_8S1_04_002"],
         "relation": "exact",
         "note": "中国共产党诞生"},

    53: {"kp_ids": ["KP_8S1_05_001"],
         "relation": "exact",
         "note": "北伐战争"},

    54: {"kp_ids": ["KP_8S1_05_002"],
         "relation": "exact",
         "note": "毛泽东开辟井冈山道路"},

    55: {"kp_ids": ["KP_8S1_05_003"],
         "relation": "exact",
         "note": "中国工农红军长征 = 长征与遵义会议"},

    56: {"kp_ids": ["KP_8S1_06_001"],
         "relation": "exact",
         "note": "从九一八到西安事变"},

    57: {"kp_ids": ["KP_8S1_06_002"],
         "relation": "exact",
         "note": "七七事变与全民族抗战"},

    58: {"kp_ids": ["KP_8S1_06_002","KP_8S1_06_003"],
         "relation": "partial",
         "note": "正面战场和敌后战场的抗战（归入全面抗战+抗战胜利）"},

    59: {"kp_ids": ["KP_8S1_06_003"],
         "relation": "exact",
         "note": "抗日战争的胜利"},

    60: {"kp_ids": ["KP_8S1_07_001"],
         "relation": "partial",
         "note": "内战爆发（归入解放战争KP）"},

    61: {"kp_ids": ["KP_8S1_07_001"],
         "relation": "exact",
         "note": "人民解放战争的胜利"},

    62: {"kp_ids": [],
         "relation": "none",
         "note": "近代经济和社会生活的变化 — 我们KP体系未覆盖"},

    63: {"kp_ids": [],
         "relation": "none",
         "note": "近代教育文化事业的发展 — 我们KP体系未覆盖"},

    # ── 八年级下（topic 64-83）───────────────────────────────────────
    64: {"kp_ids": ["KP_8S2_01_001"],
         "relation": "exact",
         "note": "中华人民共和国成立"},

    65: {"kp_ids": ["KP_8S2_01_002"],
         "relation": "exact",
         "note": "抗美援朝"},

    66: {"kp_ids": ["KP_8S2_01_003"],
         "relation": "exact",
         "note": "土地改革"},

    67: {"kp_ids": ["KP_8S2_02_001"],
         "relation": "exact",
         "note": "工业化的起步 = 第一个五年计划"},

    68: {"kp_ids": ["KP_8S2_02_001"],
         "relation": "partial",
         "note": "人民代表大会制度的确立（归入一五计划KP，可补充独立KP）"},

    69: {"kp_ids": ["KP_8S2_02_002"],
         "relation": "exact",
         "note": "三大改造"},

    70: {"kp_ids": ["KP_8S2_02_003"],
         "relation": "partial",
         "note": "艰辛探索 = 大跃进+人民公社（归入探索与曲折KP）"},

    71: {"kp_ids": ["KP_8S2_02_003"],
         "relation": "partial",
         "note": "建设成就（两弹一星等，归入探索与曲折KP）"},

    72: {"kp_ids": ["KP_8S2_03_001"],
         "relation": "exact",
         "note": "伟大的历史转折 = 改革开放的决策（十一届三中全会）"},

    73: {"kp_ids": ["KP_8S2_03_002"],
         "relation": "exact",
         "note": "经济体制改革 = 农村和城市经济体制改革"},

    74: {"kp_ids": ["KP_8S2_03_003"],
         "relation": "exact",
         "note": "对外开放 = 对外开放格局的形成"},

    75: {"kp_ids": ["KP_8S2_03_004"],
         "relation": "exact",
         "note": "建设中国特色社会主义"},

    76: {"kp_ids": ["KP_8S2_03_005"],
         "relation": "exact",
         "note": "为实现中国梦而努力奋斗 = 中国梦与新时代成就"},

    77: {"kp_ids": ["KP_8S2_04_001"],
         "relation": "exact",
         "note": "民族大团结 = 民族区域自治制度"},

    78: {"kp_ids": ["KP_8S2_04_002","KP_8S2_04_003"],
         "relation": "partial",
         "note": "香港澳门回归、海峡两岸交往 = 香港澳门回归+海峡两岸关系"},

    79: {"kp_ids": [],
         "relation": "none",
         "note": "钢铁长城（国防建设）— 我们KP体系未覆盖，建议补充"},

    80: {"kp_ids": ["KP_8S2_05_001"],
         "relation": "exact",
         "note": "独立自主的和平外交 = 和平共处五项原则+万隆会议"},

    81: {"kp_ids": ["KP_8S2_05_002"],
         "relation": "exact",
         "note": "外交事业的发展 = 恢复联合国席位+中美关系正常化"},

    82: {"kp_ids": ["KP_8S2_06_001"],
         "relation": "exact",
         "note": "科技文化成就 = 新中国科技文化成就"},

    83: {"kp_ids": [],
         "relation": "none",
         "note": "社会生活的变迁 — 我们KP体系未覆盖"},

    # ── 九年级上（topic 84-106）──────────────────────────────────────
    84: {"kp_ids": ["KP_9S1_01_001"],
         "relation": "exact",
         "note": "古代埃及"},

    85: {"kp_ids": ["KP_9S1_01_002"],
         "relation": "exact",
         "note": "古代两河流域"},

    86: {"kp_ids": ["KP_9S1_01_003"],
         "relation": "exact",
         "note": "古代印度 = 古代印度文明与种姓制度"},

    87: {"kp_ids": ["KP_9S1_02_001"],
         "relation": "exact",
         "note": "希腊城邦和亚历山大帝国 = 希腊城邦与民主政治"},

    88: {"kp_ids": ["KP_9S1_02_002"],
         "relation": "exact",
         "note": "罗马城邦和罗马帝国 = 罗马的兴起与发展"},

    89: {"kp_ids": ["KP_9S1_02_003"],
         "relation": "exact",
         "note": "希腊罗马古典文化"},

    90: {"kp_ids": ["KP_9S1_03_001"],
         "relation": "partial",
         "note": "基督教的兴起和法兰克王国（归入西欧封建制度与庄园）"},

    91: {"kp_ids": ["KP_9S1_03_001"],
         "relation": "partial",
         "note": "西欧庄园（归入西欧封建制度与庄园）"},

    92: {"kp_ids": [],
         "relation": "none",
         "note": "中世纪城市和大学的兴起 — 我们KP体系未覆盖"},

    93: {"kp_ids": ["KP_9S1_03_002"],
         "relation": "exact",
         "note": "拜占庭帝国和《查士丁尼法典》"},

    94: {"kp_ids": [],
         "relation": "none",
         "note": "古代日本 — 我们KP体系未覆盖"},

    95: {"kp_ids": ["KP_9S1_04_001"],
         "relation": "exact",
         "note": "阿拉伯帝国 = 阿拉伯帝国与伊斯兰文化"},

    96: {"kp_ids": [],
         "relation": "none",
         "note": "西欧经济和社会的发展 — 我们KP体系未覆盖"},

    97: {"kp_ids": ["KP_9S1_05_001"],
         "relation": "exact",
         "note": "文艺复兴运动 = 文艺复兴"},

    98: {"kp_ids": ["KP_9S1_05_002"],
         "relation": "exact",
         "note": "探寻新航路 = 新航路的开辟"},

    99: {"kp_ids": ["KP_9S1_05_003"],
         "relation": "exact",
         "note": "早期殖民掠夺"},

    100: {"kp_ids": ["KP_9S1_06_001"],
          "relation": "exact",
          "note": "君主立宪制的英国 = 英国资产阶级革命"},

    101: {"kp_ids": ["KP_9S1_06_002"],
          "relation": "exact",
          "note": "美国的独立 = 美国独立战争"},

    102: {"kp_ids": ["KP_9S1_06_003"],
          "relation": "exact",
          "note": "法国大革命和拿破仑帝国"},

    103: {"kp_ids": ["KP_9S2_01_002"],
          "relation": "exact",
          "note": "俄国的改革 = 俄国农奴制改革"},

    104: {"kp_ids": ["KP_9S2_01_003"],
          "relation": "exact",
          "note": "美国内战 = 美国内战（南北战争）"},

    105: {"kp_ids": ["KP_9S2_01_004"],
          "relation": "exact",
          "note": "日本明治维新"},

    106: {"kp_ids": ["KP_9S1_07_002"],
          "relation": "exact",
          "note": "马克思主义的诞生和国际工人运动的兴起"},

    # ── 九年级下（topic 107-127）─────────────────────────────────────
    107: {"kp_ids": ["KP_9S2_01_001"],
          "relation": "exact",
          "note": "殖民地人民的反抗斗争"},

    108: {"kp_ids": [],
          "relation": "none",
          "note": "近代科学（哥白尼牛顿等）— 我们KP体系未覆盖"},

    109: {"kp_ids": [],
          "relation": "none",
          "note": "近代文化（贝多芬托尔斯泰等）— 我们KP体系未覆盖"},

    110: {"kp_ids": ["KP_9S2_03_001"],
          "relation": "exact",
          "note": "第一次世界大战"},

    111: {"kp_ids": ["KP_9S2_03_002"],
          "relation": "exact",
          "note": "列宁与十月革命 = 俄国十月革命"},

    112: {"kp_ids": ["KP_9S2_03_003"],
          "relation": "exact",
          "note": "《凡尔赛条约》和《九国公约》 = 凡尔赛体系与华盛顿体系"},

    113: {"kp_ids": ["KP_9S2_03_004"],
          "relation": "exact",
          "note": "苏联的社会主义建设 = 苏联社会主义建设"},

    114: {"kp_ids": [],
          "relation": "none",
          "note": "亚非拉民族民主运动的高涨 — 我们KP体系未覆盖"},

    115: {"kp_ids": ["KP_9S2_04_001"],
          "relation": "exact",
          "note": "罗斯福新政"},

    116: {"kp_ids": ["KP_9S2_04_002"],
          "relation": "partial",
          "note": "法西斯国家的侵略扩张（归入法西斯主义与二战KP）"},

    117: {"kp_ids": ["KP_9S2_04_002"],
          "relation": "exact",
          "note": "第二次世界大战 = 法西斯主义与第二次世界大战"},

    118: {"kp_ids": ["KP_9S2_05_001"],
          "relation": "exact",
          "note": "冷战"},

    119: {"kp_ids": ["KP_9S2_05_003"],
          "relation": "exact",
          "note": "战后资本主义的新变化 = 二战后资本主义的新变化"},

    120: {"kp_ids": ["KP_9S2_05_002"],
          "relation": "partial",
          "note": "社会主义的发展与挫折（归入苏联解体KP）"},

    121: {"kp_ids": [],
          "relation": "none",
          "note": "亚非拉国家的新发展 — 我们KP体系未覆盖"},

    122: {"kp_ids": ["KP_9S1_07_001"],
          "relation": "exact",
          "note": "第一次工业革命"},

    123: {"kp_ids": ["KP_9S2_02_001"],
          "relation": "exact",
          "note": "第二次工业革命"},

    124: {"kp_ids": [],
          "relation": "none",
          "note": "工业化国家的社会变化 — 我们KP体系未覆盖"},

    125: {"kp_ids": [],
          "relation": "none",
          "note": "不断发展的现代社会 — 我们KP体系未覆盖"},

    126: {"kp_ids": ["KP_9S2_06_002"],
          "relation": "exact",
          "note": "联合国与世界贸易组织"},

    127: {"kp_ids": ["KP_9S2_06_001"],
          "relation": "exact",
          "note": "冷战后的世界格局"},
}
