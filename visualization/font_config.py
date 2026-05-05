# -*- coding: utf-8 -*-
"""
字体配置模块
解决matplotlib中文显示问题
"""
import matplotlib.pyplot as plt
import platform


def set_chinese_font():
    """
    设置matplotlib中文字体
    根据不同操作系统选择合适的中文字体
    """
    system = platform.system()

    if system == 'Windows':
        # Windows系统使用SimHei或Microsoft YaHei
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
    elif system == 'Darwin':  # macOS
        plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'SimHei']
    else:  # Linux
        plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'SimHei', 'Noto Sans CJK SC']

    # 解决负号显示问题
    plt.rcParams['axes.unicode_minus'] = False


def get_available_chinese_fonts():
    """
    获取系统中可用的中文字体列表
    用于调试字体问题
    """
    from matplotlib import font_manager

    fonts = font_manager.findSystemFonts(fontpaths=None, fontext='ttf')
    chinese_fonts = []

    for font in fonts:
        try:
            prop = font_manager.FontProperties(fname=font)
            name = prop.get_name()
            # 常见中文字体关键字
            if any(keyword in font.lower() for keyword in
                   ['simhei', 'simsun', 'microsoft yahei', 'heiti', 'songti',
                    'kaiti', 'noto sans cjk', 'wenquanyi', 'arial unicode']):
                chinese_fonts.append((font, name))
        except:
            pass

    return chinese_fonts


if __name__ == "__main__":
    # 测试字体配置
    print("正在测试中文字体配置...")
    print(f"操作系统: {platform.system()}")

    # 显示可用字体
    fonts = get_available_chinese_fonts()
    print(f"\n找到 {len(fonts)} 个可能的中文字体:")
    for font, name in fonts[:10]:  # 只显示前10个
        print(f"  - {name}: {font}")

    # 测试绘图
    set_chinese_font()

    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [1, 4, 9])
    ax.set_title('中文标题测试 (Chinese Title Test)')
    ax.set_xlabel('X轴 (X Axis)')
    ax.set_ylabel('Y轴 (Y Axis)')

    plt.savefig('test_chinese_font.png')
    print("\n测试图表已保存为 test_chinese_font.png")
    plt.close()
