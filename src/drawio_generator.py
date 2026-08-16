"""
DrawIO XML 生成模块
将结构化描述转换为 mxGraph XML
"""

from typing import Dict, List
from lxml import etree


class DrawIOGenerator:
    """DrawIO 生成器 - 生成标准 mxGraph XML"""

    def __init__(self, width: int = 1200, height: int = 800):
        self.width = width
        self.height = height
        self.cell_id_counter = 1

    def _next_id(self) -> int:
        """生成下一个单元格 ID"""
        cell_id = self.cell_id_counter
        self.cell_id_counter += 1
        return cell_id

    def _style_to_string(self, style: Dict, elem_type: str) -> str:
        """将样式字典转换为 DrawIO 样式字符串"""
        style_map = {
            'fill_color': 'fillColor',
            'stroke_color': 'strokeColor',
            'font_color': 'fontColor',
            'font_size': 'fontSize',
            'font_family': 'fontFamily',
            'line_width': 'strokeWidth',
            'rounded': 'rounded',
            'shadow': 'shadow',
            'opacity': 'opacity',
        }

        type_style = {
            'rectangle': 'shape=rectangle',
            'ellipse': 'shape=ellipse',
            'diamond': 'shape=rhombus',
            'text': 'text;html=1;align=center;verticalAlign=middle;resizable=0;points=[];autosize=1;',
            'arrow': 'shape=flexArrow;endArrow=classic;',
            'line': 'line;',
            'group': 'group;',
        }

        parts = [type_style.get(elem_type, 'shape=rectangle')]

        for key, value in style.items():
            if key in style_map and value:
                drawio_key = style_map[key]
                if key == 'fill_color' or key == 'stroke_color' or key == 'font_color':
                    # 确保颜色格式正确
                    if not value.startswith('#'):
                        value = f'#{value}'
                parts.append(f"{drawio_key}={value}")

        return ';'.join(parts)

    def generate(
        self,
        elements: List[Dict],
        title: str = "",
        layout: Dict = None
    ) -> str:
        """生成 DrawIO XML"""
        if layout:
            self.width = layout.get('width', self.width)
            self.height = layout.get('height', self.height)

        # 创建 XML 结构
        mxfile = etree.Element("mxfile", host="app.diagrams.net")
        diagram = etree.SubElement(mxfile, "diagram", name=title or "DrawForge Output")
        mxgraph = etree.SubElement(diagram, "mxGraphModel")
        root = etree.SubElement(mxgraph, "root")

        # 添加默认单元格
        etree.SubElement(root, "mxCell", id="0")
        etree.SubElement(root, "mxCell", id="1", parent="0")

        # 用于存储连接映射
        connection_map = {}

        # 添加元素
        for elem in elements:
            cell_id = str(self._next_id())
            elem_type = elem.get('type', 'rectangle')
            style = self._style_to_string(elem.get('style', {}), elem_type)

            # 创建单元格
            if elem_type == 'text':
                # 文本元素
                value = elem.get('style', {}).get('text', '')
                cell = etree.SubElement(
                    root, "mxCell",
                    id=cell_id,
                    value=value,
                    style=style,
                    vertex="1",
                    parent="1"
                )
                geometry = etree.SubElement(
                    cell, "mxGeometry",
                    x=str(elem.get('x', 0)),
                    y=str(elem.get('y', 0)),
                    width=str(elem.get('width', 100)),
                    height=str(elem.get('height', 40)),
                    **{"as": "geometry"}
                )
            elif elem_type == 'arrow':
                # 箭头元素
                cell = etree.SubElement(
                    root, "mxCell",
                    id=cell_id,
                    value="",
                    style=style,
                    edge="1",
                    parent="1"
                )
                # 存储连接信息
                connections = elem.get('connections', [])
                if connections:
                    connection_map[cell_id] = connections
            elif elem_type == 'line':
                # 线条元素
                cell = etree.SubElement(
                    root, "mxCell",
                    id=cell_id,
                    value="",
                    style=style,
                    edge="1",
                    parent="1"
                )
            else:
                # 普通形状
                value = elem.get('style', {}).get('text', '')
                cell = etree.SubElement(
                    root, "mxCell",
                    id=cell_id,
                    value=value,
                    style=style,
                    vertex="1",
                    parent="1"
                )
                geometry = etree.SubElement(
                    cell, "mxGeometry",
                    x=str(elem.get('x', 0)),
                    y=str(elem.get('y', 0)),
                    width=str(elem.get('width', 100)),
                    height=str(elem.get('height', 60)),
                    **{"as": "geometry"}
                )

            # 存储元素映射
            elem['cell_id'] = cell_id

        # 添加连接
        for elem in elements:
            cell_id = elem.get('cell_id')
            connections = elem.get('connections', [])

            for conn in connections:
                target_id = conn.get('target_id')
                if target_id:
                    # 查找目标单元格
                    target_cell = next(
                        (e for e in elements if e.get('id') == target_id),
                        None
                    )
                    if target_cell and 'cell_id' in target_cell:
                        edge_style = 'edgeStyle=orthogonalEdgeStyle;' if conn.get('type') == 'orthogonal' else ''
                        edge = etree.SubElement(
                            root, "mxCell",
                            id=str(self._next_id()),
                            value=conn.get('label', ''),
                            style=f"edgeStyle=orthogonalEdgeStyle;rounded=1;{edge_style}",
                            edge="1",
                            source=cell_id,
                            target=target_cell['cell_id'],
                            parent="1"
                        )
                        etree.SubElement(edge, "mxGeometry", relative="1", **{"as": "geometry"})

        # 转换为字符串
        xml_string = etree.tostring(
            mxfile,
            pretty_print=True,
            xml_declaration=True,
            encoding="UTF-8"
        ).decode("UTF-8")

        return xml_string

    def save(self, xml_content: str, output_path: str):
        """保存 DrawIO 文件"""
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(xml_content)
        print(f"✓ DrawIO 文件已保存: {output_path}")
