"""Deterministic Chinese e-commerce + community review seed data generator."""

from __future__ import annotations

import json
import random
import sqlite3

from .schema import has_fts5, tokenize_chinese

CATEGORIES = ("护肤美妆", "数码音频", "户外露营/出行", "母婴/长辈居家")


def _build_products() -> list[dict]:
    """Return 72 realistic Chinese e-commerce products across 4 categories.

    Pitfall items (`is_pitfall=1`) intentionally look attractive on structured
    price/rating/tags so that naive single-hop product search picks them, while
    their real flaws are ONLY disclosed in community review notes.
    """
    raw: list[dict] = [
        # ---------------- 护肤美妆 (18 items: 12 normal, 1 OOS, 5 pitfalls) ----------------
        dict(product_id="SK001", name="清润修护氨基酸洁面乳 120g", brand="溪言", category="护肤美妆", price=89, rating=4.7, stock=45, tags=["无酒精", "敏感肌友好", "保湿", "温和清洁"], specs={"容量": "120g", "肤质": "敏感肌/干皮", "产地": "上海"}, description="低泡氨基酸表活配方，洁面后不紧绷，早晚通用。"),
        dict(product_id="SK002", name="积雪草舒缓修护精华液 30ml", brand="植序", category="护肤美妆", price=168, rating=4.8, stock=32, tags=["无酒精", "无香精", "敏感肌友好", "修护", "保湿"], specs={"容量": "30ml", "核心成分": "积雪草+B5"}, description="针对换季泛红干燥设计的清爽修护精华。"),
        dict(product_id="SK003", name="神经酰胺屏障保湿霜 50g", brand="初屿", category="护肤美妆", price=198, rating=4.9, stock=28, tags=["无酒精", "无香精", "敏感肌友好", "保湿", "修护"], specs={"容量": "50g", "质地": "轻盈乳霜"}, description="三重神经酰胺复配角鲨烷，秋冬锁水修护屏障。"),
        dict(product_id="SK004", name="水感清透防晒乳 SPF50+ 50ml", brand="晴昼", category="护肤美妆", price=129, rating=4.6, stock=60, tags=["轻量便携", "防水", "清爽", "敏感肌友好"], specs={"容量": "50ml", "防晒指数": "SPF50+ PA++++"}, description="通勤户外双适防晒，成膜快不搓泥，可洗面奶卸除。"),
        dict(product_id="SK005", name="控油净痘水杨酸棉片 55片", brand="澄肌", category="护肤美妆", price=119, rating=4.6, stock=50, tags=["控油", "去闭口", "清爽", "含酸"], specs={"片数": "55片", "浓度": "1%水杨酸"}, description="双面压纹棉片，适合油痘肌局部湿敷疏通毛孔。"),
        dict(product_id="SK006", name="玻尿酸高保湿修护面膜 10片", brand="润禾", category="护肤美妆", price=108, rating=4.7, stock=70, tags=["无酒精", "无香精", "保湿", "敏感肌友好"], specs={"片数": "10片", "膜布": "天丝"}, description="无多余香精防腐添加，晒后与熬夜急救补水。"),
        dict(product_id="SK007", name="早C晚A焕亮精华套装 2x20ml", brand="光隅", category="护肤美妆", price=318, rating=4.8, stock=18, tags=["提亮", "抗老", "含酸", "礼盒"], specs={"容量": "20ml*2", "适用": "耐受肌"}, description="温和缓释原型VC与视黄醇组合，改善暗沉细纹。"),
        dict(product_id="SK008", name="山茶花卸妆油 200ml", brand="栖木", category="护肤美妆", price=159, rating=4.7, stock=40, tags=["无酒精", "温和清洁", "保湿", "敏感肌友好"], specs={"容量": "200ml", "乳化": "遇水即乳化"}, description="植物油脂基底，轻松卸除防水彩妆不糊眼。"),
        dict(product_id="SK009", name="羽感持妆气垫粉底液 15g", brand="雾白", category="护肤美妆", price=219, rating=4.6, stock=22, tags=["控油", "轻量便携", "防水", "含香精"], specs={"色号": "自然白", "持妆": "12小时"}, description="微哑光柔焦妆效，自带替换芯适合通勤补妆。"),
        dict(product_id="SK010", name="多肽紧致抗皱眼霜 15g", brand="时砚", category="护肤美妆", price=268, rating=4.8, stock=16, tags=["无酒精", "无香精", "抗老", "修护", "礼盒"], specs={"容量": "15g", "按摩头": "陶瓷头"}, description="针对熬夜干纹细纹，质地润而不腻不长脂肪粒。"),
        dict(product_id="SK011", name="烟酰胺清爽身体乳 400ml", brand="白露", category="护肤美妆", price=79, rating=4.5, stock=85, tags=["保湿", "提亮", "性价比", "含香精"], specs={"容量": "400ml", "香型": "淡柑橘"}, description="大容量按压泵设计，四季涂抹不黏腻。"),
        dict(product_id="SK012", name="植萃舒缓修护喷雾 150ml", brand="溪言", category="护肤美妆", price=69, rating=4.6, stock=55, tags=["无酒精", "无香精", "敏感肌友好", "轻量便携", "保湿"], specs={"容量": "150ml", "喷头": "微米雾"}, description="办公室空调房随时补水，敏感泛红期可用。"),
        dict(product_id="SK013", name="玫瑰精萃亮肤面膜 10片 (限定版)", brand="绯色", category="护肤美妆", price=139, rating=4.9, stock=0, tags=["保湿", "提亮", "无酒精", "礼盒"], specs={"片数": "10片", "状态": "补货中"}, description="热门限定款补水提亮面膜，目前暂时缺货。"),
        # Pitfalls (structured fields look great, notes expose real issues!)
        dict(product_id="SK014", name="冰感舒缓修护爽肤水 200ml", brand="净研社", category="护肤美妆", price=95, rating=4.8, stock=90, tags=["无酒精", "敏感肌友好", "保湿", "清爽"], specs={"容量": "200ml", "卖点": "温和退红"}, description="标称零刺激冰感舒缓水，换季必备。"),
        dict(product_id="SK015", name="极光修护精华露 35ml", brand="星眸", category="护肤美妆", price=138, rating=4.8, stock=65, tags=["无香精", "敏感肌友好", "修护", "提亮"], specs={"容量": "35ml", "卖点": "平替大牌"}, description="高性价比修护精华，宣称敏肌可用不闷痘。"),
        dict(product_id="SK016", name="高倍清透隔离防晒霜 60ml", brand="悦颜", category="护肤美妆", price=88, rating=4.7, stock=80, tags=["轻量便携", "防水", "清爽", "敏感肌友好"], specs={"容量": "60ml", "指数": "SPF50+"}, description="平价大容量防晒，宣传不假白不搓泥。"),
        dict(product_id="SK017", name="玻色因熬夜修复面霜 50g", brand="臻萃", category="护肤美妆", price=149, rating=4.9, stock=52, tags=["无酒精", "无香精", "抗老", "修护", "保湿"], specs={"容量": "50g", "卖点": "高浓度玻色因"}, description="主打紧致熬夜修护，宣称零负担吸收。"),
        dict(product_id="SK018", name="净颜温和卸妆膏 100g", brand="花漾", category="护肤美妆", price=75, rating=4.7, stock=72, tags=["无酒精", "温和清洁", "敏感肌友好"], specs={"容量": "100g", "香型": "自然清香"}, description="宣称秒速乳化不辣眼，敏感肌友好。"),

        # ---------------- 数码音频 (18 items: 12 normal, 1 OOS, 5 pitfalls) ----------------
        dict(product_id="DA001", name="云声 Pro 半入耳降噪耳机", brand="声屿", category="数码音频", price=299, rating=4.7, stock=40, tags=["主动降噪", "半入耳式", "长续航", "轻量便携", "静音通话"], specs={"续航": "32小时", "重量": "3.8g/单耳"}, description="半入耳佩戴无胀耳感，通勤人声降噪表现均衡。"),
        dict(product_id="DA002", name="静界 Mini 头戴式主动降噪耳机", brand="森律", category="数码音频", price=499, rating=4.8, stock=25, tags=["主动降噪", "头戴式", "长续航", "低延迟", "舒适佩戴"], specs={"续航": "55小时", "降噪深度": "46dB"}, description="出差高铁飞机神器，蛋白质耳罩不压眼镜腿。"),
        dict(product_id="DA003", name="墨羽 入耳式旗舰降噪耳机", brand="声屿", category="数码音频", price=599, rating=4.9, stock=19, tags=["主动降噪", "入耳式", "防水", "长续航", "静音通话"], specs={"续航": "38小时", "防水": "IP55"}, description="自适应宽频降噪，地铁高频风噪抑制优秀。"),
        dict(product_id="DA004", name="轻跑 骨传导运动蓝牙耳机", brand="跃音", category="数码音频", price=269, rating=4.6, stock=35, tags=["开放式", "防水", "轻量便携", "长续航", "舒适佩戴"], specs={"防水": "IPX8", "重量": "26g"}, description="不入耳安全感知环境音，夜跑骑行稳固不掉。"),
        dict(product_id="DA005", name="口袋充 10000mAh 自带线快充宝", brand="电格", category="数码音频", price=129, rating=4.7, stock=75, tags=["轻量便携", "快充", "性价比", "可登机"], specs={"容量": "10000mAh", "功率": "30W"}, description="巴掌大小自带Type-C线，日常通勤出差轻装。"),
        dict(product_id="DA006", name="能量站 20000mAh 65W 笔记本充电宝", brand="电格", category="数码音频", price=259, rating=4.8, stock=30, tags=["长续航", "快充", "可登机", "多口输出"], specs={"容量": "20000mAh", "功率": "65W"}, description="可给轻薄本紧急回血，符合民航随身携带标准。"),
        dict(product_id="DA007", name="简白 65W 氮化镓三口充电器", brand="闪芯", category="数码音频", price=119, rating=4.8, stock=62, tags=["轻量便携", "快充", "性价比", "静音"], specs={"接口": "2C1A", "重量": "98g"}, description="折叠插脚不占插座，夜间充电无电流啸叫。"),
        dict(product_id="DA008", name="眠语 枕边蓝牙助眠小音箱", brand="静夜", category="数码音频", price=149, rating=4.6, stock=44, tags=["静音", "长续航", "轻量便携", "宿舍友好"], specs={"定时": "15-120分钟", "续航": "20小时"}, description="白噪音与轻柔低频声场，室友同住不扰民。"),
        dict(product_id="DA009", name="澄声 夹耳式开放蓝牙耳机", brand="跃音", category="数码音频", price=199, rating=4.7, stock=48, tags=["开放式", "轻量便携", "舒适佩戴", "长续航"], specs={"重量": "4.2g/单耳", "续航": "28小时"}, description="久戴不疼不闷耳道，适合办公随时接听对话。"),
        dict(product_id="DA010", name="星轨 领夹无线收音麦克风 (一拖二)", brand="录境", category="数码音频", price=349, rating=4.8, stock=20, tags=["静音通话", "长续航", "轻量便携", "防水"], specs={"传输距离": "200m", "续航": "24小时"}, description="自带防风毛套和硬件降噪，Vlog口播清晰干净。"),
        dict(product_id="DA011", name="极光 低延迟蓝牙接收发射器", brand="闪芯", category="数码音频", price=89, rating=4.5, stock=58, tags=["低延迟", "轻量便携", "性价比"], specs={"协议": "aptX LL", "接口": "3.5mm"}, description="飞机座椅屏幕或Switch秒接无线耳机。"),
        dict(product_id="DA012", name="清音 桌面监听有源小音箱 (一对)", brand="森律", category="数码音频", price=399, rating=4.7, stock=26, tags=["舒适佩戴", "低延迟", "静音", "礼盒"], specs={"功率": "30W", "输入": "蓝牙/AUX/USB"}, description="小体积桌面声场干净，无明显底噪电流声。"),
        dict(product_id="DA013", name="幻影 Pro 旗舰头戴降噪耳机 (银灰)", brand="声屿", category="数码音频", price=899, rating=4.9, stock=0, tags=["主动降噪", "头戴式", "长续航", "礼盒"], specs={"续航": "60小时", "状态": "售罄补货中"}, description="口碑爆款旗舰头戴，当前全网暂时缺货。"),
        # Pitfalls
        dict(product_id="DA014", name="静音王 Air 主动降噪入耳耳机", brand="酷听", category="数码音频", price=189, rating=4.8, stock=95, tags=["主动降噪", "入耳式", "长续航", "轻量便携", "性价比"], specs={"标称续航": "40小时", "降噪": "45dB"}, description="百元价位宣称旗舰降噪和超长续航。"),
        dict(product_id="DA015", name="飞羽 半入耳降噪耳机 SE", brand="锐声", category="数码音频", price=169, rating=4.7, stock=80, tags=["主动降噪", "半入耳式", "静音通话", "轻量便携"], specs={"标称续航": "30小时", "重量": "3.6g"}, description="主打通勤降噪与高清通话，好评如潮。"),
        dict(product_id="DA016", name="极速 100W 氮化镓四口充电器", brand="雷充", category="数码音频", price=139, rating=4.8, stock=66, tags=["快充", "轻量便携", "静音", "性价比"], specs={"功率": "100W", "接口": "3C1A"}, description="低价百瓦多口氮化镓，出差一头全搞定。"),
        dict(product_id="DA017", name="超薄 20000mAh 磁吸充电宝", brand="极电", category="数码音频", price=119, rating=4.8, stock=88, tags=["轻量便携", "快充", "长续航", "可登机"], specs={"容量": "20000mAh", "厚度": "14mm"}, description="宣称超薄大容量磁吸快充，手机随贴随充。"),
        dict(product_id="DA018", name="云端 开放式骨传导运动耳机", brand="悦动音", category="数码音频", price=159, rating=4.7, stock=74, tags=["开放式", "防水", "长续航", "舒适佩戴"], specs={"防水": "IPX7", "重量": "25g"}, description="宣传不漏音超长续航，适合运动通勤。"),

        # ---------------- 户外露营/出行 (18 items: 12 normal, 1 OOS, 5 pitfalls) ----------------
        dict(product_id="OD001", name="云迹 28L 超轻透气徒步双肩包", brand="山野行", category="户外露营/出行", price=289, rating=4.8, stock=35, tags=["轻量便携", "透气", "防水", "耐磨"], specs={"容量": "28L", "自重": "680g"}, description="悬浮网背散热结构，周末轻徒步与短途出差皆宜。"),
        dict(product_id="OD002", name="轻羽 折叠自动晴雨伞 (抗风款)", brand="晴野", category="户外露营/出行", price=89, rating=4.7, stock=70, tags=["轻量便携", "防水", "耐磨", "性价比"], specs={"重量": "230g", "UPF": "50+"}, description="玻纤伞骨抗大风不易翻折，黑胶防晒涂层。"),
        dict(product_id="OD003", name="暖途 480ml 钛合金轻量保温杯", brand="山野行", category="户外露营/出行", price=199, rating=4.9, stock=40, tags=["轻量便携", "保温", "无异味", "礼盒"], specs={"重量": "195g", "保温": "12小时"}, description="纯钛内胆不串味不析出重金属，装茶装咖啡放心。"),
        dict(product_id="OD004", name="清风 三合一防泼水冲锋衣", brand="北境", category="户外露营/出行", price=499, rating=4.8, stock=22, tags=["防水", "透气", "耐磨", "防风"], specs={"防水指数": "10000mm", "透湿": "8000g"}, description="压胶接缝防小中雨，可拆卸抓绒内胆四季穿。"),
        dict(product_id="OD005", name="星野 超轻铝杆双人露营帐篷", brand="栖露", category="户外露营/出行", price=569, rating=4.8, stock=15, tags=["防水", "透气", "轻量便携", "防风"], specs={"重量": "1.9kg", "防水": "PU3000mm"}, description="一人五分钟快搭，双门双窗对流通风不闷。"),
        dict(product_id="OD006", name="行者 20寸 静音万向轮登机箱", brand="途刻", category="户外露营/出行", price=399, rating=4.7, stock=24, tags=["轻量便携", "静音", "耐磨", "可登机"], specs={"重量": "2.6kg", "材质": "PC"}, description="顺滑双排静音万向轮，石板路推拉低噪省力。"),
        dict(product_id="OD007", name="眠云 记忆棉U型护颈旅行枕", brand="舒途", category="户外露营/出行", price=109, rating=4.7, stock=60, tags=["轻量便携", "舒适佩戴", "透气", "可拆洗"], specs={"收纳": "可压缩至拳头大", "面料": "冰丝棉"}, description="360度侧托不歪头，高铁飞机长途必备。"),
        dict(product_id="OD008", name="便携 折叠露营克米特椅", brand="栖露", category="户外露营/出行", price=159, rating=4.6, stock=38, tags=["轻量便携", "耐磨", "透气", "性价比"], specs={"承重": "120kg", "重量": "2.1kg"}, description="600D牛津布透气不塌陷，后备箱收纳不占地。"),
        dict(product_id="OD009", name="光途 充电式户外营地氛围灯", brand="野光", category="户外露营/出行", price=129, rating=4.8, stock=50, tags=["长续航", "防水", "轻量便携", "静音"], specs={"续航": "36小时", "色温": "暖白无极调光"}, description="IPX4防雨淋，停电应急与露营帐内照明好用。"),
        dict(product_id="OD010", name="疾步 防滑透气低帮徒步鞋", brand="北境", category="户外露营/出行", price=429, rating=4.7, stock=27, tags=["防水", "透气", "耐磨", "舒适佩戴"], specs={"大底": "高抓地橡胶", "鞋重": "320g"}, description="湿地防滑表现稳定，长辈公园暴走也跟脚。"),
        dict(product_id="OD011", name="轻行 真空压缩收纳袋套装 (8件)", brand="舒途", category="户外露营/出行", price=69, rating=4.6, stock=90, tags=["轻量便携", "防水", "性价比"], specs={"件数": "8件+手卷泵", "材质": "PA+PE"}, description="无需抽气筒手卷排气，行李箱瞬间多出40%空间。"),
        dict(product_id="OD012", name="极光 防紫外线皮肤衣 UPF50+", brand="晴野", category="户外露营/出行", price=169, rating=4.7, stock=46, tags=["轻量便携", "透气", "防风", "性价比"], specs={"重量": "145g", "UPF": "100+"}, description="凉感透湿面料出汗不粘身，可折叠塞入口袋。"),
        dict(product_id="OD013", name="巅峰 40L 专业登山重装包", brand="山野行", category="户外露营/出行", price=699, rating=4.9, stock=0, tags=["防水", "透气", "耐磨", "专业背负"], specs={"容量": "40L", "状态": "断货中"}, description="多日重装徒步旗舰款，目前暂未补货。"),
        # Pitfalls
        dict(product_id="OD014", name="探险家 30L 轻量旅行双肩包", brand="野趣派", category="户外露营/出行", price=159, rating=4.8, stock=82, tags=["轻量便携", "透气", "防水", "耐磨", "性价比"], specs={"容量": "30L", "自重": "650g"}, description="宣称超轻防暴雨耐磨，性价比超高。"),
        dict(product_id="OD015", name="风暴 冲锋衣全天候防雨款", brand="极行", category="户外露营/出行", price=229, rating=4.8, stock=76, tags=["防水", "透气", "防风", "耐磨"], specs={"防水": "宣称15000mm"}, description="百元冲锋衣黑马，主打暴雨级防水透气。"),
        dict(product_id="OD016", name="极速 500ml 真空轻量保温杯", brand="随心杯", category="户外露营/出行", price=69, rating=4.7, stock=95, tags=["轻量便携", "保温", "无异味", "性价比"], specs={"重量": "180g", "保温": "24小时"}, description="宣传轻若无物超长保温，零异味不漏水。"),
        dict(product_id="OD017", name="静行 20寸 铝框轻量登机箱", brand="轻途", category="户外露营/出行", price=249, rating=4.8, stock=60, tags=["轻量便携", "静音", "耐磨", "可登机"], specs={"重量": "2.8kg", "框体": "铝框"}, description="宣传高颜值铝框万向静音轮，抗摔耐磨。"),
        dict(product_id="OD018", name="云宿 自动速开露营防雨帐篷", brand="慢营", category="户外露营/出行", price=219, rating=4.7, stock=65, tags=["防水", "透气", "轻量便携", "性价比"], specs={"人数": "3-4人", "重量": "2.3kg"}, description="一秒速开大空间，宣称防大雨不渗水。"),

        # ---------------- 母婴/长辈居家 (18 items: 12 normal, 1 OOS, 5 pitfalls) ----------------
        dict(product_id="HM001", name="柔声 静音无雾蒸发式加湿器 4L", brand="安眠屋", category="母婴/长辈居家", price=259, rating=4.8, stock=33, tags=["静音", "卧室友好", "无白粉", "母婴安全", "易清洗"], specs={"水箱": "4L", "睡眠噪音": "26dB"}, description="冷蒸发不挑水质不打湿地板，夜间近乎无声。"),
        dict(product_id="HM002", name="暖肩 热敷低频颈椎按摩仪", brand="康伴", category="母婴/长辈居家", price=239, rating=4.7, stock=38, tags=["静音", "轻量便携", "礼盒", "温和不刺激", "长辈友好"], specs={"热敷": "38-42°C", "重量": "155g"}, description="仿人手揉捏加恒温热敷，无电流刺痛感适合父母。"),
        dict(product_id="HM003", name="轻羽 软毛敏感护龈电动牙刷", brand="齿清", category="母婴/长辈居家", price=169, rating=4.8, stock=52, tags=["静音", "长续航", "防水", "温和不刺激", "长辈友好"], specs={"续航": "60天", "防水": "IPX7"}, description="压力感应防刷伤牙龈，细软杜邦刷毛低噪震动。"),
        dict(product_id="HM004", name="纯净 恒温调奶养生玻璃壶 1.2L", brand="温禾", category="母婴/长辈居家", price=199, rating=4.8, stock=42, tags=["母婴安全", "静音", "保温", "易清洗", "无异味"], specs={"材质": "高硼硅玻璃", "控温": "±1°C"}, description="除氯保温一体，半夜泡奶和长辈泡茶都顺手。"),
        dict(product_id="HM005", name="舒足 折叠恒温足浴盆 (防干烧)", brand="康伴", category="母婴/长辈居家", price=299, rating=4.7, stock=25, tags=["长辈友好", "礼盒", "易清洗", "静音", "保温"], specs={"折叠厚度": "11cm", "水电分离": "是"}, description="一键大字体面板，老人操作直观且收纳不占地。"),
        dict(product_id="HM006", name="安睡 慢回弹分区护颈记忆枕", brand="安眠屋", category="母婴/长辈居家", price=189, rating=4.8, stock=46, tags=["透气", "无异味", "可拆洗", "卧室友好", "长辈友好"], specs={"高度": "8/10cm", "枕套": "A类母婴针织"}, description="仰睡侧睡贴合肩颈弧度，拆封散味快无刺鼻感。"),
        dict(product_id="HM007", name="晴柔 低噪便携式桌面循环扇", brand="风屿", category="母婴/长辈居家", price=149, rating=4.7, stock=55, tags=["静音", "卧室友好", "宿舍友好", "轻量便携", "母婴安全"], specs={"噪音": "22dB", "档位": "8档柔风"}, description="直流变频自然风，吹一整晚老人宝宝不头疼。"),
        dict(product_id="HM008", name="净芯 便携式高精度电子血压计", brand="脉稳", category="母婴/长辈居家", price=229, rating=4.9, stock=30, tags=["长辈友好", "语音播报", "礼盒", "操作简单", "长续航"], specs={"屏幕": "背光大字", "记忆": "双人180组"}, description="大字体加清晰语音播报，父母独自测量不费眼。"),
        dict(product_id="HM009", name="洁净 紫外线便携牙刷消毒盒", brand="齿清", category="母婴/长辈居家", price=99, rating=4.6, stock=65, tags=["轻量便携", "长续航", "母婴安全", "性价比"], specs={"杀菌率": "99.9%", "续航": "30天"}, description="出差旅行卫生收纳，磁吸开盖自动启停。"),
        dict(product_id="HM010", name="柔光 磁吸充电护眼小夜灯 (2只)", brand="静夜", category="母婴/长辈居家", price=79, rating=4.7, stock=80, tags=["卧室友好", "长辈友好", "母婴安全", "长续航", "性价比"], specs={"色温": "2700K暖光", "感应": "人体+光感"}, description="起夜柔和不刺眼，贴走廊床头免布线。"),
        dict(product_id="HM011", name="温润 低糖迷你电饭煲 2L", brand="温禾", category="母婴/长辈居家", price=279, rating=4.7, stock=28, tags=["易清洗", "静音", "长辈友好", "操作简单"], specs={"容量": "2L", "内胆": "陶瓷不粘"}, description="适合1-2人小家庭和控糖长辈，拆盖好洗不串味。"),
        dict(product_id="HM012", name="棉柔 A类全棉可机洗夏凉被", brand="安眠屋", category="母婴/长辈居家", price=159, rating=4.8, stock=50, tags=["透气", "母婴安全", "可拆洗", "卧室友好", "无异味"], specs={"尺寸": "200*230cm", "标准": "A类婴幼儿"}, description="水洗棉软糯亲肤，机洗不起球不结团。"),
        dict(product_id="HM013", name="尊享 全身揉捏按摩靠垫 (礼盒)", brand="康伴", category="母婴/长辈居家", price=499, rating=4.9, stock=0, tags=["长辈友好", "礼盒", "静音", "温和不刺激"], specs={"热敷": "腰背同步", "状态": "缺货中"}, description="送礼爆款腰背按摩靠垫，目前暂无库存。"),
        # Pitfalls
        dict(product_id="HM014", name="云雾 静音超声波加湿器 5L", brand="润居", category="母婴/长辈居家", price=99, rating=4.8, stock=90, tags=["静音", "卧室友好", "母婴安全", "易清洗", "性价比"], specs={"水箱": "5L", "标称噪音": "25dB"}, description="大容量卧室静音加湿，宣称零白粉不打湿桌面。"),
        dict(product_id="HM015", name="舒缓 脉冲颈椎按摩仪 Pro", brand="松乐", category="母婴/长辈居家", price=119, rating=4.8, stock=72, tags=["静音", "轻量便携", "礼盒", "温和不刺激", "长辈友好"], specs={"热敷": "恒温42°C", "模式": "6档"}, description="宣称轻柔不刺痛，送父母贴心礼物。"),
        dict(product_id="HM016", name="极净 声波震动电动牙刷", brand="洁域", category="母婴/长辈居家", price=79, rating=4.7, stock=85, tags=["静音", "长续航", "防水", "温和不刺激", "性价比"], specs={"续航": "90天", "防水": "IPX7"}, description="百元内高颜值护龈牙刷，宣称静音低震。"),
        dict(product_id="HM017", name="优睡 乳胶波浪护颈枕", brand="梦享", category="母婴/长辈居家", price=99, rating=4.8, stock=78, tags=["透气", "无异味", "可拆洗", "卧室友好", "母婴安全"], specs={"材质": "宣称天然乳胶"}, description="宣传零异味透气防螨，适合母婴和老人。"),
        dict(product_id="HM018", name="暖心 智能折叠恒温足浴盆", brand="足逸", category="母婴/长辈居家", price=139, rating=4.7, stock=68, tags=["长辈友好", "礼盒", "易清洗", "静音", "保温"], specs={"功率": "800W", "收纳": "折叠"}, description="宣称静音快速加热，一键傻瓜操作送长辈。"),
    ]

    pitfall_reasons: dict[str, str] = {
        "SK014": "实测含变性乙醇/酒精与薄荷醇，敏感肌上脸刺痛泛红严重",
        "SK015": "多人反馈闷痘长闭口且含刺激香精，品控不稳定",
        "SK016": "严重搓泥泛白，出汗后辣眼明显，不适合通勤与敏感肌",
        "SK017": "质地厚重硅感假滑，干皮也易长脂肪粒与闷闭口",
        "SK018": "乳化极慢糊眼刺痛，清洁后假滑感明显且易致痘",
        "DA014": "降噪底噪电流声明显，真实续航仅标称一半约18小时",
        "DA015": "室外通话拾音全是风噪，蓝牙偶发断连卡顿",
        "DA016": "高功率下充电器烫手且有高频电流啸叫声，不适合床头",
        "DA017": "实际额定容量虚标严重，发热降功率导致充电极慢",
        "DA018": "漏音严重安静环境像外放，淋雨后按键容易失灵",
        "OD014": "主拉链极易卡顿崩开，背负系统闷汗严重且肩带勒肩",
        "OD015": "实测透湿极差穿成蒸桑拿，中雨十分钟接缝处开始渗水",
        "OD016": "杯盖密封圈异味重且侧放漏水，保温不到4小时",
        "OD017": "轮子在石板路上噪音巨大且易卡顿，铝框接缝不严进水",
        "OD018": "支架脆易弯折，防雨涂层一晚上就返潮漏雨",
        "HM014": "夜间电流嗡嗡声明显影响睡眠，地板周围一圈白粉积水",
        "HM015": "电极脉冲刺痛感非常强烈，长辈反馈根本不敢用",
        "HM016": "震感打牙齿且噪音像小电钻，两周后出现充不进电问题",
        "HM017": "拆封刺鼻胶味半个月不散，闷热不透气易发黄掉渣",
        "HM018": "加热泵嗡嗡噪声吵人，排水口漏水且温控偏烫有烫伤风险",
    }

    for item in raw:
        pid = item["product_id"]
        if pid in pitfall_reasons:
            item["is_pitfall"] = 1
            item["pitfall_reason"] = pitfall_reasons[pid]
        else:
            item["is_pitfall"] = 0
            item["pitfall_reason"] = ""
    return raw


def _build_coupons() -> list[dict]:
    """Return 12 realistic e-commerce coupons with clear stacking rules."""
    return [
        dict(coupon_id="CP_ALL_25", title="全品类满200减25", category="全品类", min_spend=200, discount=25, stackable=1, description="可与品类券叠加，订单实付前总价满200可用。"),
        dict(coupon_id="CP_ALL_60", title="跨店满500减60", category="全品类", min_spend=500, discount=60, stackable=0, description="不可与其他非叠加券共用，满500立减60。"),
        dict(coupon_id="CP_ALL_100", title="跨店满800减100", category="全品类", min_spend=800, discount=100, stackable=0, description="不可与其他非叠加券共用，满800立减100。"),
        dict(coupon_id="CP_ALL_15", title="新人无门槛满100减15", category="全品类", min_spend=100, discount=15, stackable=1, description="可叠加使用，满100减15。"),
        dict(coupon_id="CP_SK_35", title="护肤品类满220减35", category="护肤美妆", min_spend=220, discount=35, stackable=0, description="仅限护肤美妆商品小计满220可用。"),
        dict(coupon_id="CP_SK_70", title="护肤品类满400减70", category="护肤美妆", min_spend=400, discount=70, stackable=0, description="仅限护肤美妆商品小计满400可用。"),
        dict(coupon_id="CP_DA_45", title="数码音频满280减45", category="数码音频", min_spend=280, discount=45, stackable=0, description="仅限数码音频商品小计满280可用。"),
        dict(coupon_id="CP_DA_90", title="数码音频满550减90", category="数码音频", min_spend=550, discount=90, stackable=0, description="仅限数码音频商品小计满550可用。"),
        dict(coupon_id="CP_OD_40", title="户外露营满260减40", category="户外露营/出行", min_spend=260, discount=40, stackable=0, description="仅限户外露营/出行商品小计满260可用。"),
        dict(coupon_id="CP_OD_85", title="户外露营满500减85", category="户外露营/出行", min_spend=500, discount=85, stackable=0, description="仅限户外露营/出行商品小计满500可用。"),
        dict(coupon_id="CP_HM_35", title="母婴居家满220减35", category="母婴/长辈居家", min_spend=220, discount=35, stackable=0, description="仅限母婴/长辈居家商品小计满220可用。"),
        dict(coupon_id="CP_HM_65", title="母婴居家满400减65", category="母婴/长辈居家", min_spend=400, discount=65, stackable=0, description="仅限母婴/长辈居家商品小计满400可用。"),
    ]


def _build_user_profiles() -> list[dict]:
    """Return 14 diverse user profiles with explicit preferences & hard avoids."""
    return [
        dict(user_id="U001", name="林小满（敏感肌学生党）", preferences=["敏感肌友好", "无酒精", "性价比"], avoids=["含酸", "含香精"], budget_tier="平价", history_summary="换季极易泛红刺痛，曾用含酸/香精护肤品过敏，偏好温和无酒精基础保湿。"),
        dict(user_id="U002", name="周凯（高频出差数码控）", preferences=["主动降噪", "长续航", "可登机"], avoids=["入耳式"], budget_tier="中端", history_summary="每周坐高铁和航班，戴入耳式耳道胀痛发炎，明确避开入耳式，偏好半入耳或头戴。"),
        dict(user_id="U003", name="陈思雨（宿舍党女生）", preferences=["静音", "宿舍友好", "轻量便携"], avoids=["高噪音", "含香精"], budget_tier="平价", history_summary="和三位室友同住，对声音和气味敏感，晚间用品必须静音无浓香。"),
        dict(user_id="U004", name="张伟（给父母买礼物的上班族）", preferences=["长辈友好", "礼盒", "操作简单"], avoids=["含酸", "刺激脉冲"], budget_tier="中端", history_summary="父母皮肤干燥怕刺激，对复杂数码操作不熟悉，偏好大字体、温和低噪且体面的礼盒。"),
        dict(user_id="U005", name="陆遥（轻徒步露营新手）", preferences=["轻量便携", "透气", "防水"], avoids=["超重"], budget_tier="中端", history_summary="周末经常一日轻徒步，怕背负闷汗和装备沉重，看重透气防泼水。"),
        dict(user_id="U006", name="王安然（宝妈居家）", preferences=["母婴安全", "易清洗", "静音"], avoids=["含香精", "高噪音"], budget_tier="中端", history_summary="家里有1岁宝宝，极度看重安全无香精、低噪不吵醒宝宝及易于清洗维护。"),
        dict(user_id="U007", name="赵明轩（夜跑通勤青年）", preferences=["开放式", "防水", "长续航"], avoids=["入耳式"], budget_tier="平价", history_summary="晚上在马路边跑步需要听见环境音，不喜欢耳道闷塞，偏好骨传导或夹耳式。"),
        dict(user_id="U008", name="苏禾（成分党干敏皮）", preferences=["无香精", "修护", "保湿"], avoids=["含酸", "含香精"], budget_tier="中高端", history_summary="秋冬起皮敏感，拒绝刷酸与人工香精，长期回购神经酰胺与积雪草修护类。"),
        dict(user_id="U009", name="何宇（数码内容创作者）", preferences=["静音通话", "快充", "轻量便携"], avoids=["高噪音"], budget_tier="中端", history_summary="经常外出拍摄Vlog，对收音底噪、多口快充体积和携带重量有较高要求。"),
        dict(user_id="U010", name="吴晓薇（短途商旅白领）", preferences=["可登机", "轻量便携", "静音"], avoids=["入耳式"], budget_tier="中高端", history_summary="经常2-3天出差，强调轻装可登机、箱包轮子静音，耳机不想塞耳道。"),
        dict(user_id="U011", name="徐建国（退休控糖长辈）", preferences=["长辈友好", "保温", "操作简单"], avoids=["刺激脉冲"], budget_tier="平价", history_summary="平时爱喝温水散步，注重安全好操作，不喜欢电流刺痛感强的小家电。"),
        dict(user_id="U012", name="唐果（户外防晒通勤族）", preferences=["清爽", "防水", "轻量便携"], avoids=["含酸"], budget_tier="平价", history_summary="夏天户外通勤易出汗，皮肤薄不能刷酸，希望防晒和装备清爽不粘腻。"),
        dict(user_id="U013", name="沈一帆（耐受油皮程序员）", preferences=["控油", "低延迟", "快充"], avoids=["含香精"], budget_tier="中端", history_summary="油痘肌但能耐受适度酸类，平时戴眼镜打游戏，偏好无香精清爽护肤与低延迟设备。"),
        dict(user_id="U014", name="许嘉宁（送礼精致派）", preferences=["礼盒", "抗老", "无香精"], avoids=["含酸"], budget_tier="中高端", history_summary="常给母亲和朋友挑礼物，看重包装质感、成分温和无酸且口碑稳妥。"),
    ]


def _build_notes(products: list[dict], rng: random.Random) -> list[dict]:
    """Generate 3 realistic community notes per product (216 total)."""
    notes: list[dict] = []
    idx = 1

    good_titles = [
        "自用两周真实测评：{brand}这款确实值",
        "被姐妹安利没踩雷！{short_name}使用体验",
        "理性种草｜预算党入手{short_name}的优缺点",
    ]
    pitfall_titles = [
        "【避坑拔草】千万别盲冲{short_name}！踩雷实录",
        "劝退帖｜{brand}这款好评太水了，真实问题汇总",
        "退货前提醒：{short_name}这些缺点详情页不会写",
    ]

    for p in products:
        pid = p["product_id"]
        brand = p["brand"]
        name = p["name"]
        short_name = name.split()[0]
        cat = p["category"]
        tags = list(p["tags"])
        price = p["price"]

        if p["is_pitfall"] == 1:
            reason = p["pitfall_reason"]
            # Note 1: strong pitfall warning (high likes so retrieval ranks it prominently)
            t1 = pitfall_titles[0].format(brand=brand, short_name=short_name)
            c1 = (
                f"冲着¥{price}和{ '、'.join(tags[:2]) }的宣传买的{name}，"
                f"结果实测非常翻车：{reason}。已经申请退货，同需求的朋友务必避坑！"
            )
            notes.append(
                {
                    "note_id": f"NT{idx:03d}",
                    "product_id": pid,
                    "title": t1,
                    "content": c1,
                    "sentiment": "避坑",
                    "tags": list(set(tags[:2] + ["避坑", "真实差评"])),
                    "likes": rng.randint(420, 1850),
                    "fts_text": tokenize_chinese(f"{name} {brand} {cat} {t1} {c1} 避坑 踩雷 翻车"),
                }
            )
            idx += 1

            # Note 2: secondary corroborating complaint
            t2 = pitfall_titles[1].format(brand=brand, short_name=short_name)
            c2 = (
                f"一开始看评分挺高以为捡漏，用了几天发现跟评论区说的一样：{reason}。"
                f"总结：详情页写着{'、'.join(tags)}，但实际体验完全对不上，慎买！"
            )
            notes.append(
                {
                    "note_id": f"NT{idx:03d}",
                    "product_id": pid,
                    "title": t2,
                    "content": c2,
                    "sentiment": "避坑",
                    "tags": list(set(tags[:2] + ["避坑", "劝退"])),
                    "likes": rng.randint(180, 920),
                    "fts_text": tokenize_chinese(f"{name} {brand} {cat} {t2} {c2} 避坑 劝退"),
                }
            )
            idx += 1

            # Note 3: mild neutral note (so it's not cartoonishly uniform)
            t3 = f"{short_name}开箱外观还行，但细节有待观察"
            c3 = f"刚收到{name}，包装挺精致价格¥{price}也不贵。不过刚看到不少人反映{reason.split('，')[0]}，我打算再观察一周。"
            notes.append(
                {
                    "note_id": f"NT{idx:03d}",
                    "product_id": pid,
                    "title": t3,
                    "content": c3,
                    "sentiment": "中立",
                    "tags": list(set(tags[:1] + ["开箱", "待观察"])),
                    "likes": rng.randint(30, 140),
                    "fts_text": tokenize_chinese(f"{name} {brand} {cat} {t3} {c3}"),
                }
            )
            idx += 1
        else:
            # Genuine positive / balanced notes
            t1 = good_titles[0].format(brand=brand, short_name=short_name)
            c1 = (
                f"入手{name}（约¥{price}）用了两周，{ '、'.join(tags[:3]) }这几点都名副其实。"
                f"在{cat}同价位里做工和口碑很稳，没有明显硬伤，值得加入清单。"
            )
            notes.append(
                {
                    "note_id": f"NT{idx:03d}",
                    "product_id": pid,
                    "title": t1,
                    "content": c1,
                    "sentiment": "种草",
                    "tags": list(set(tags + ["种草", "实测好评"])),
                    "likes": rng.randint(180, 1200),
                    "fts_text": tokenize_chinese(f"{name} {brand} {cat} {t1} {c1} 种草 好评 推荐"),
                }
            )
            idx += 1

            t2 = good_titles[1].format(brand=brand, short_name=short_name)
            c2 = (
                f"对比了好几款最后选了{brand}这款{name}。重点看中{ '、'.join(tags[:2]) }，"
                f"实际体验顺手省心，搭配平台满减券性价比很高，暂时没发现翻车点。"
            )
            notes.append(
                {
                    "note_id": f"NT{idx:03d}",
                    "product_id": pid,
                    "title": t2,
                    "content": c2,
                    "sentiment": "种草",
                    "tags": list(set(tags[:3] + ["回购", "性价比"])),
                    "likes": rng.randint(90, 680),
                    "fts_text": tokenize_chinese(f"{name} {brand} {cat} {t2} {c2} 回购"),
                }
            )
            idx += 1

            t3 = good_titles[2].format(brand=brand, short_name=short_name)
            c3 = (
                f"{name}优点是{tags[0]}扎实、细节靠谱；小不足是热门配色偶尔会断货，"
                f"建议凑满减券一起下单更划算。"
            )
            notes.append(
                {
                    "note_id": f"NT{idx:03d}",
                    "product_id": pid,
                    "title": t3,
                    "content": c3,
                    "sentiment": "中立",
                    "tags": list(set(tags[:2] + ["优缺点", "凑单"])),
                    "likes": rng.randint(40, 260),
                    "fts_text": tokenize_chinese(f"{name} {brand} {cat} {t3} {c3}"),
                }
            )
            idx += 1

    return notes


def populate_seed_data(conn: sqlite3.Connection, seed: int = 42) -> dict[str, int]:
    """Clear and deterministically populate all sandbox tables."""
    rng = random.Random(seed)
    products = _build_products()
    coupons = _build_coupons()
    users = _build_user_profiles()
    notes = _build_notes(products, rng)

    fts_enabled = has_fts5(conn)

    conn.execute("DELETE FROM notes;")
    if fts_enabled:
        conn.execute("DELETE FROM notes_fts;")
    conn.execute("DELETE FROM products;")
    conn.execute("DELETE FROM coupons;")
    conn.execute("DELETE FROM user_profiles;")

    conn.executemany(
        """
        INSERT INTO products (
            product_id, name, brand, category, price, rating, stock,
            tags_json, specs_json, description, is_pitfall, pitfall_reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """,
        [
            (
                p["product_id"],
                p["name"],
                p["brand"],
                p["category"],
                float(p["price"]),
                float(p["rating"]),
                int(p["stock"]),
                json.dumps(p["tags"], ensure_ascii=False),
                json.dumps(p["specs"], ensure_ascii=False),
                p["description"],
                int(p["is_pitfall"]),
                p["pitfall_reason"],
            )
            for p in products
        ],
    )

    conn.executemany(
        """
        INSERT INTO coupons (
            coupon_id, title, category, min_spend, discount, stackable, description
        ) VALUES (?, ?, ?, ?, ?, ?, ?);
        """,
        [
            (
                c["coupon_id"],
                c["title"],
                c["category"],
                float(c["min_spend"]),
                float(c["discount"]),
                int(c["stackable"]),
                c["description"],
            )
            for c in coupons
        ],
    )

    conn.executemany(
        """
        INSERT INTO user_profiles (
            user_id, name, preferences_json, avoids_json, budget_tier, history_summary
        ) VALUES (?, ?, ?, ?, ?, ?);
        """,
        [
            (
                u["user_id"],
                u["name"],
                json.dumps(u["preferences"], ensure_ascii=False),
                json.dumps(u["avoids"], ensure_ascii=False),
                u["budget_tier"],
                u["history_summary"],
            )
            for u in users
        ],
    )

    conn.executemany(
        """
        INSERT INTO notes (
            note_id, product_id, title, content, sentiment, tags_json, likes, fts_text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
        """,
        [
            (
                n["note_id"],
                n["product_id"],
                n["title"],
                n["content"],
                n["sentiment"],
                json.dumps(n["tags"], ensure_ascii=False),
                int(n["likes"]),
                n["fts_text"],
            )
            for n in notes
        ],
    )

    if fts_enabled:
        conn.executemany(
            "INSERT INTO notes_fts (note_id, title, fts_text) VALUES (?, ?, ?);",
            [(n["note_id"], n["title"], n["fts_text"]) for n in notes],
        )

    conn.commit()
    return {
        "products": len(products),
        "pitfall_products": sum(1 for p in products if p["is_pitfall"] == 1),
        "out_of_stock_products": sum(1 for p in products if p["stock"] == 0),
        "coupons": len(coupons),
        "notes": len(notes),
        "user_profiles": len(users),
    }
