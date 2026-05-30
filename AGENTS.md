# AGENTS.md

本文件用于约束 AI coding agent / Codex / 自动化开发助手在本仓库中的行为。  
本项目是一个已有的 **Qt / QML / C++ 视觉算法工程**，已集成 OpenCV、Eigen、Ceres Solver，并已有一个 2D 显示组件，功能类似 Cognex VisionPro 的 CogDisplay。

当前长期目标是在现有工程中逐 phase 实现一个完整的 **2D Shape Matching / 形状匹配算法**。  
所有 agent 必须遵守本文件中的工程边界、实现节奏、坐标约定和质量要求。

---

## 1. 工作方式

本项目采用 **phase-by-phase** 的开发模式。

每次任务只允许实现当前指定的 phase。  
不要提前实现后续 phase，也不要把多个 phase 混在一次提交中。

推荐 phase 顺序：

```text
Phase 0：基础设施、数据结构、坐标系、参数体系、几何工具函数
Phase 1：模板建模
Phase 2：输入图像预处理与三层金字塔
Phase 3：第三层阈值分割与连通域候选生成
Phase 4：候选区域过滤与原图 ROI 映射
Phase 5：原图 ROI 亚像素边缘提取
Phase 6：360° Oriented Chamfer 响应图粗匹配
Phase 7：小型 LM / Ceres 位姿精修
Phase 8：候选排序、去重、评分和最终输出
Phase 9：Debug 可视化和参数闭环
Phase 10：性能优化与测试验证
```

如果用户给出了某个 phase 的专门提示词，应以该 phase 提示词为准。  
本文件是长期通用约束，phase 提示词是当前任务约束。

---

## 2. 当前工程背景

工程已有：

```text
Qt / QML / C++
OpenCV
Eigen
Ceres Solver
2D 显示组件，类似 VisionPro CogDisplay
```

实现算法时应优先复用现有工程基础设施，不要重复造 UI、图像显示、日志、项目配置或线程系统。

---

## 3. 最高优先级原则

### 3.1 最小侵入

不要大规模重构已有工程。  
不要无故移动已有文件。  
不要破坏现有 QML、C++、构建系统、显示组件或业务逻辑。

### 3.2 phase 边界

如果当前任务是 Phase N，只实现 Phase N 需要的内容。  
允许为后续 phase 预留接口、数据结构和注释，但不允许实现后续 phase 的核心算法。

例如：

```text
Phase 0 可以定义 TemplateModel，但不能提取模板边缘。
Phase 0 可以定义 ShapeMatcher::match() 空壳，但不能实现匹配。
Phase 1 可以构建模板模型，但不能执行在线图像匹配。
Phase 6 可以实现响应图搜索，但不能把 LM 精修提前塞进去。
```

### 3.3 可编译优先

每次修改后必须尽量保证工程可编译。  
如果无法实际运行构建命令，最终说明中必须明确写出原因和未验证项。

### 3.4 核心算法与 UI 解耦

形状匹配算法核心应保持为普通 C++ 模块。  
不要把算法逻辑写进 QML。  
不要让核心算法强依赖具体显示控件。

UI / QML / 显示组件应通过 adapter、DTO、debug overlay 或结果结构与算法模块通信。

---

## 4. 目录与命名建议

优先遵循现有项目结构。  
如果项目没有明确视觉算法目录，建议新增：

```text
src/shape_matcher/
```

或：

```text
src/vision/shape_match/
```

推荐文件拆分：

```text
ShapeMatcherTypes.hpp / .cpp
ShapeMatcherParams.hpp / .cpp
ShapeMatcherGeometry.hpp / .cpp
ShapeMatcherDebug.hpp / .cpp
ShapeMatcher.hpp / .cpp
TemplateBuilder.hpp / .cpp
PyramidBuilder.hpp / .cpp
CandidateGenerator.hpp / .cpp
EdgeExtractor.hpp / .cpp
ResponseMatcher.hpp / .cpp
PoseRefiner.hpp / .cpp
CandidateRanker.hpp / .cpp
```

不要把所有算法堆进一个巨大文件。  
Public header 中不要使用 `using namespace`。

命名空间应遵循工程已有风格。若没有统一风格，建议：

```cpp
namespace vision::shape_matching
{
}
```

---

## 5. 坐标系约定

所有形状匹配代码必须遵守统一坐标系。

### 5.1 图像坐标系

```text
x 轴向右
y 轴向下
单位为 pixel
浮点坐标表示连续像素坐标
OpenCV 矩形语义为半开区间
```

OpenCV `cv::Rect` / `cv::Rect2f` 语义：

```text
左上角: x, y
尺寸: width, height
范围: [x, x + width), [y, y + height)
```

### 5.2 金字塔坐标系

```text
Level0：原图
Level1：1/2 图
Level2：1/4 图，即粗定位第三层
```

不要硬编码 Level2 到 Level0 的比例为 4。  
应根据实际图像尺寸计算：

```cpp
scaleX = static_cast<double>(level0.width)  / level2.width;
scaleY = static_cast<double>(level0.height) / level2.height;
```

原因：`pyrDown` 遇到奇数尺寸时，尺寸不一定严格除以 2 或 4。

### 5.3 ROI 坐标系

ROI 局部坐标原点为 `roi0` 左上角。

```cpp
global.x = roi0.x + local.x;
global.y = roi0.y + local.y;

local.x = global.x - roi0.x;
local.y = global.y - roi0.y;
```

### 5.4 模板坐标系

模板点应保存为相对模板中心的中心化坐标：

```cpp
q = p - templateCenter;
```

其中：

```text
p：模板图中的边缘点
q：模板坐标系下的中心化点
```

默认模板中心可使用模板 bbox 中心，后续允许用户指定 origin。

### 5.5 角度约定

`angleDeg` 使用度，公开结果统一归一化到：

```text
[0, 360)
```

在图像坐标系中，`angleDeg > 0` 表示视觉上的逆时针旋转，并应与 OpenCV `getRotationMatrix2D` 的正角度视觉方向一致。

中心化点 `q = (qx, qy)` 旋转 `angleDeg` 后，再平移到图像坐标 `t = (tx, ty)`：

```cpp
double c = std::cos(angleRad);
double s = std::sin(angleRad);

double x = tx + c * qx + s * qy;
double y = ty - s * qx + c * qy;
```

方向向量 normal / tangent 只旋转，不平移：

```cpp
double nx2 = c * nx + s * ny;
double ny2 = -s * nx + c * ny;
```

必须通过统一几何工具函数完成旋转和位姿变换，禁止在各模块中散落手写不同版本的旋转公式。

---

## 6. ShapePoint 建模要求

后续算法应使用富边缘点模型，而不是只保存 `(x, y)`。

建议核心点模型包含：

```cpp
struct ShapePoint
{
    cv::Point2f p;        // 模板中为中心化坐标；ROI 中为局部坐标
    cv::Point2f n;        // 单位法向量 normal
    cv::Point2f t;        // 单位切向量 tangent

    float gradMag = 0.0f;
    float contrast = 0.0f;
    EdgePolarity polarity = EdgePolarity::Unknown;

    float curvature = 0.0f;
    float cornerness = 0.0f;

    int contourId = -1;
    int contourIndex = -1;
    float arcLength = 0.0f;

    float reliability = 1.0f;
    float weight = 1.0f;
};
```

法向量来自灰度梯度方向。  
切向量可由法向量得到：

```cpp
t = {-n.y, n.x};
```

匹配初期默认使用无向法线：

```cpp
orientationScore = abs(dot(nTemplate, nRoi));
```

不要一开始强制使用极性硬约束。  
极性可在图像条件稳定后作为 soft / strict 模式加入。

---

## 7. 模板模型要求

模板模型应至少承载：

```text
模板图尺寸
模板 bbox
模板中心
模板外接矩形面积
模板前景面积
宽高比
填充率
ShapePoint 列表
轮廓索引
方向直方图，可选
曲率直方图，可选
模型名称和版本
```

模板点必须以模板中心为原点保存。  
后续匹配时通过 `Pose2D` 变换到 ROI 或原图坐标系。

---

## 8. 参数体系要求

所有算法参数应集中定义，不要散落魔法数字。  
参数结构应支持：

```text
默认值
validate()
normalize()
JSON / QVariantMap 序列化，可选
```

推荐参数组：

```text
EdgeExtractionParams
SegmentationParams
CandidateFilterParams
RoiParams
ResponseParams
LmRefineParams
ShapeMatcherParams
```

参数校验不应主要依赖抛异常，应返回 ValidationResult 或等价结构。

示例规则：

```text
cannyLow < cannyHigh
thresholdLow <= thresholdHigh
threshold 范围为 [0, 255]
sobelAperture 只能为 3 / 5 / 7
LM iterations 建议为 3~5
ROI padding >= 0
Chamfer sigma > 0
```

---

## 9. 调试数据与可视化边界

可以定义通用 debug DTO，但不要在核心算法中直接绑定显示控件。

推荐 debug 数据包括：

```text
输入灰度图
Level1 / Level2 图
Level2 阈值 mask
Level2 边缘图
连通域 label 图
候选框
ROI
ROI 边缘图
distance map
response map
初始 pose
精修 pose
模板边缘叠加点
```

显示组件接入应放在后续 UI / adapter 层。  
核心算法只输出结构化数据和 debug snapshot。

---

## 10. 算法总体方向

最终算法的高层流程为：

```text
1. 模板建模
2. 输入图像转灰度
3. 构建三层金字塔
4. 在 Level2 灰度图上阈值分割
5. 连通域分析
6. 使用面积、bbox 面积、宽高比、填充率过滤候选
7. 候选区域映射回原图
8. 原图 ROI 加 padding
9. 在 ROI 中提取亚像素边缘
10. 构建 ROI distance map / normal map
11. 进行 360° Oriented Chamfer 响应搜索
12. 得到初始 x, y, angle
13. 使用 LM / Ceres 精修位姿
14. 计算 responseScore、RMS、inlierRatio、orientationConsistency
15. 候选排序、NMS、输出最终结果
```

低分辨率阶段只负责“找得到”，不要过度严格。  
原图 ROI 阶段负责“找得准”。  
LM 只做小范围精修，不承担大范围搜索。

---

## 11. Phase 边界细则

### Phase 0

允许：

```text
定义数据结构
定义参数结构
定义坐标转换函数
定义几何工具函数
定义 MatchResult / Candidate / DebugData
定义 ShapeMatcher 空壳
添加基础测试
```

禁止：

```text
模板建模
图像金字塔构建
边缘提取
阈值分割
连通域
响应图
LM
实际 match()
UI 接入
```

### Phase 1

允许：

```text
输入模板图和 ROI / mask
计算模板 bbox、foregroundArea、fillRatio、aspectRatio
提取模板边缘点
计算 normal、tangent、gradMag、polarity、reliability、weight
生成 TemplateModel
```

禁止：

```text
在线匹配
候选生成
响应图
LM 精修
```

### Phase 2

允许：

```text
输入图像转灰度
构建 Level0 / Level1 / Level2
计算 PyramidGeometry
生成 Level2 边缘图和阈值 mask 的基础数据
```

禁止：

```text
正式连通域候选生成
Chamfer 匹配
LM
```

### Phase 3

允许：

```text
Level2 阈值分割
形态学处理
连通域分析
粗候选生成
候选几何特征计算
```

禁止：

```text
ROI 亚像素边缘
响应图
LM
```

### Phase 4

允许：

```text
候选过滤
Level2 到 Level0 映射
ROI 生成
ROI padding
ROI 越界裁剪
```

禁止：

```text
ROI 边缘提取
响应图
LM
```

### Phase 5

允许：

```text
原图 ROI 边缘提取
亚像素定位
ROI ShapePoint 建模
distance map / normal map 构建
```

禁止：

```text
360° 响应图搜索
LM
```

### Phase 6

允许：

```text
360° Oriented Chamfer 响应图
粗到细角度搜索
初始 pose 输出
```

禁止：

```text
LM / Ceres 精修
最终复杂评分系统
```

### Phase 7

允许：

```text
LM / Ceres 位姿精修
point-to-line residual
Huber loss
步长限制
RMS 和 inlierRatio 计算
```

禁止：

```text
重写前面 phase 的核心架构
```

### Phase 8

允许：

```text
候选综合评分
NMS 去重
最终 MatchResult
失败判断
```

### Phase 9

允许：

```text
显示组件 adapter
debug overlay
参数 UI 闭环
导出调试数据
```

### Phase 10

允许：

```text
性能优化
并行化
模板角度预计算
角度 coarse-to-fine 优化
测试集评估
```

---

## 12. OpenCV / Eigen / Ceres 使用规则

### OpenCV

允许用于：

```text
cv::Mat
cv::Point2f
cv::Rect / Rect2f
cv::Size
图像处理
边缘提取
distanceTransform
connectedComponentsWithStats
```

### Eigen

允许用于：

```text
向量 / 矩阵工具
后续 LM / Ceres 数据结构
OpenCV 点与 Eigen 向量转换
```

### Ceres Solver

仅在进入 LM / 精修 phase 后使用。  
Phase 0~6 不应强行引入 Ceres 优化逻辑。

---

## 13. 构建系统规则

先检查现有项目使用：

```text
CMake
qmake
Qbs
其它
```

按现有方式接入，不要另起一套冲突构建系统。

如果是 CMake：

```text
将新增 .cpp / .hpp 加入已有 target
不要无故新建 target
不要破坏已有 OpenCV / Qt / Eigen 链接
```

如果是 qmake：

```text
更新 HEADERS / SOURCES
不要破坏已有 .pro / .pri 结构
```

---

## 14. 测试要求

有测试框架时，优先添加测试。  
没有测试框架时，添加可手动调用的 self-test 或至少保证编译级验证。

基础测试建议覆盖：

```text
角度归一化
signed angle diff
图像坐标旋转公式
transform / inverseTransform
ROI local/global 转换
PyramidGeometry 尺度换算
Rect floor/ceil 外扩转换
参数 validate()
TemplateGeometry 派生量计算
```

浮点比较使用 epsilon。

---

## 15. 代码质量要求

必须遵守：

```text
C++17 或项目当前标准
头文件保持清晰
实现放入 .cpp
public API 命名清楚
非法输入安全处理
不使用全局可变状态
不使用宏污染
不在 public header 里 using namespace
不写死 magic number
不吞掉重要错误
```

尽量避免：

```text
巨大函数
巨大类
UI 和算法耦合
无测试的复杂数学变换
到处复制旋转公式
到处复制坐标换算公式
```

---

## 16. 最终回复格式

每次完成代码修改后，agent 应输出：

```text
1. 新增 / 修改文件列表
2. 每个文件的作用
3. 当前 phase 完成了什么
4. 当前 phase 明确没有做什么
5. 构建 / 测试结果
6. 任何未验证项或工程假设
7. 下一 phase 的建议入口
```

不要声称完成了未实现的内容。  
如果某个测试没有运行，明确说明“未运行”以及原因。

---

## 17. 严禁事项

严禁：

```text
提前实现未指定 phase
破坏现有 UI
把算法写进 QML
无故重构整个工程
引入无关依赖
硬编码 Level2 到 Level0 比例为 4
多个坐标系公式混用
在每个模块手写不同旋转公式
LM 承担大范围搜索
只看单一 score 就输出结果
失败时强行返回看似成功的 pose
```

---

## 18. 当前推荐入口

如果当前任务是 Phase 0，推荐从以下模块开始：

```text
ShapeMatcherTypes
ShapeMatcherGeometry
ShapeMatcherParams
ShapeMatcherDebug
ShapeMatcher 空壳类
Phase0 self-test
构建系统接入
```

完成 Phase 0 后，下一步进入：

```text
Phase 1：模板建模
```

Phase 1 应基于 Phase 0 的 `TemplateModel` 和 `ShapePoint` 实现，不要重新定义一套不兼容的数据结构。
