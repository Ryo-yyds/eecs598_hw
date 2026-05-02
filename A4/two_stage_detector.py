import math
from typing import Dict, List, Optional, Tuple

import torch
import torchvision
from a4_helper import *
from common import class_spec_nms, get_fpn_location_coords, nms
from torch import nn
from torch.nn import functional as F

# 类型别名速记:
TensorDict = Dict[str, torch.Tensor]


def hello_two_stage_detector():
    print("Hello from two_stage_detector.py!")


class RPNPredictionNetwork(nn.Module):
    """
    RPN预测网络,接收来自不同级别的FPN特征图,并为每个锚框预测两个结果:
    目标性和边界框偏移量。

    Faster R-CNN通常使用(p2, p3, p4, p5)特征图。我们将排除p2,
    以便得到一个足够小可以在Colab上运行的模型。

    从概念上讲,这个模块与`FCOSPredictionNetwork`非常相似。
    """

    def __init__(
        self, in_channels: int, stem_channels: List[int], num_anchors: int = 3
    ):
        """
        参数:
            in_channels: 输入特征图的通道数。这个值与FPN的输出通道数相同。
            stem_channels: 列表,包含stem层中每个卷积层的输出通道数。
            num_anchors: 每个位置假设的锚框数量(比如`A`)。
                没有FPN的Faster R-CNN使用`A = 9`,即三个不同大小和长宽比的锚框。
                使用FPN时,通常根据FPN级别的步幅设置固定大小,因此默认`A = 3`,
                对应三个长宽比。
        """
        super().__init__()

        self.num_anchors = num_anchors
        ######################################################################
        # TODO: 创建一个由交替的3x3卷积层和RELU激活模块组成的stem。
        # RPN在目标性和边界框回归之间共享这个stem
        # (与FCOS不同,FCOS使用独立的stem)。
        #
        # 使用`in_channels`和`stem_channels`来创建这些层,
        # 上面的文档字符串告诉你它们的含义。
        # 用均值=0、标准差=0.01的正态分布初始化每个卷积层的权重,
        # 所有偏置初始化为0。使用卷积步幅=1和零填充,
        # 以保持输入特征的大小不变:记住我们需要在特征图的每个位置进行预测,
        # 我们不应该"丢失"任何位置。
        ######################################################################
        # 用以下代码填充这个列表。你可以使用`FCOSPredictionNetwork`
        # 的实现作为参考。
        stem_rpn = []
        # Replace "pass" statement with your code
        curr_in_channels = in_channels
        for out_channels in stem_channels:
            conv = nn.Conv2d(
                curr_in_channels,
                out_channels,
                kernel_size = 3,
                stride = 1,
                padding=1
            )

            nn.init.normal_(conv.weight, mean=0.0, std=0.01)
            nn.init.constant_(conv.bias, 0.0)

            stem_rpn.append(conv)
            stem_rpn.append(nn.ReLU(inplace=True))

            curr_in_channels = out_channels

        self.stem_rpn = nn.Sequential(*stem_rpn)

        # 将学生定义的层包装成`nn.Sequential`模块:
        self.stem_rpn = nn.Sequential(*stem_rpn)
        ######################################################################
        # TODO: 创建两个1x1卷积层,分别预测每个锚框在每个位置的目标性和边界框偏移量。
        #
        # 目标性通过对其logits应用sigmoid得到。但是,
        # 不要在这里初始化sigmoid模块。PyTorch的损失函数对logits有数值稳定的实现。
        ######################################################################

        # 用你的代码替换这些行,保持变量名不变。
        self.pred_obj = None  # 目标性卷积
        self.pred_box = None  # 边界框回归卷积

        # Replace "pass" statement with your code
        final_stem_channels = stem_channels[-1]
        self.pred_obj = nn.Conv2d(
            final_stem_channels,
            num_anchors,
            kernel_size = 1,
            stride = 1
        )

        self.pred_box = nn.Conv2d(
            final_stem_channels,
            num_anchors * 4,
            kernel_size = 1,
            stride = 1
        )
        for layer in [self.pred_obj, self.pred_box]:
            nn.init.normal_(layer.weight, mean=0.0, std=0.01)
            nn.init.constant_(layer.bias, 0.0)
        ######################################################################
        #                           END OF YOUR CODE                         #
        ######################################################################

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        接收单个FPN特征图并预测每个锚框在每个位置所需的量。
        格式化输出张量,使特征高度、宽度和锚框数量折叠成单一维度,
        这样便于计算损失和执行推理。

        参数:
            x: 单个FPN级别的特征图,形状为`(batch_size, fpn_channels, H, W)`。

        返回值:
            两个张量:
            1. 目标性logits: `(batch_size, H * W * num_anchors)`
            2. 边界框回归偏移量: `(batch_size, H * W * num_anchors, 4)`
        """

        ######################################################################
        # 使用上面定义的层获取预测。
        # 不要对目标性logits应用sigmoid。
        ######################################################################
        # Replace "pass" statement with your code
        out = self.stem_rpn(x)

        obj_scores = self.pred_obj(out)
        B, A, H, W = obj_scores.shape

        obj_scores = obj_scores.permute(0, 2, 3, 1).reshape(B, -1)


        box_deltas = self.pred_box(out)

        box_deltas = box_deltas.permute(0, 2, 3, 1).reshape(B, -1, 4)
        ######################################################################
        #                           END OF YOUR CODE                         #
        ######################################################################

        return obj_scores, box_deltas


@torch.no_grad()
def generate_fpn_anchors(
    locations_per_fpn_level: TensorDict,
    strides_per_fpn_level: Dict[str, int],
    stride_scale: int,
    aspect_ratios: List[float] = [0.5, 1.0, 2.0],
):
    """
    在FPN每个级别的每个位置生成多个锚框。锚框应为XYXY格式,
    并以给定位置为中心。

    参数:
        locations_per_fpn_level: FPN不同级别(p3, p4, p5)的中心点,
            已经投影到输入图像尺寸的绝对坐标。
            字典,有三个键:(p3, p4, p5),对应的张量形状为`(H * W, 2)`,
            其中H, W是FPN特征图的大小。
        strides_per_fpn_level: 字典,键与上面相同,每个键对应的整数值
            表示相应FPN级别的步幅。详见`common.py`。
        stride_scale: 每个FPN级别的方形锚框大小为
            `(此值) * (FPN级别步幅)`。默认为4,
            对于FPN级别p3, p4, p5将分别产生(32x32)、(64x64)、(128x128)的锚框。
        aspect_ratios: 每个位置考虑的锚框长宽比。
            我们认为锚框面积为`(stride_scale * FPN级别步幅) ** 2`,
            并根据每个长宽比设置每个位置的新宽度和高度:
                new_width = sqrt(area / aspect_ratio)
                new_height = area / new_width

    返回值:
        TensorDict
            字典,键与`locations_per_fpn_level`相同,值为形状`(HWA, 4)`的张量,
            表示每个FPN级别所有位置的锚框,每个位置有`A = len(aspect_ratios)`个锚框。
            所有锚框均为XYXY格式,其中心与位置对齐。
    """

    # 将这些设置为形状为`(N, A, 4)`的张量,给出XYXY格式的锚框。
    anchors_per_fpn_level = {
        level_name: None for level_name, _ in locations_per_fpn_level.items()
    }

    for level_name, locations in locations_per_fpn_level.items():
        level_stride = strides_per_fpn_level[level_name]

        # `A = len(aspect_ratios)`个锚框的列表。
        anchor_boxes = []
        for aspect_ratio in aspect_ratios:
            ##################################################################
            # TODO: 在下面实现锚框的逻辑。为单个长宽比实现向量化代码,
            # 以生成锚框。用你的代码填充上面的`anchor_boxes`列表。
            #
            # 根据`stride_scale`和`aspect_ratios`定义计算锚框的宽度和高度。
            # 然后移动位置以获得左上角和右下角坐标。
            ##################################################################
            # Replace "pass" statement with your code
            area = (stride_scale * level_stride) ** 2
            w = (area / aspect_ratio) ** 0.5
            h = area / w

            x_center = locations[:, 0]
            y_center = locations[:, 1]

            x1 = x_center - 0.5 * w
            y1 = y_center - 0.5 * h
            x2 = x_center + 0.5 * w
            y2 = y_center + 0.5 * h

            anchor_boxes.append(torch.stack([x1, y1, x2, y2], dim=1))
           
            
            ##################################################################
            #                           END OF YOUR CODE                     #
            ##################################################################

        # shape: (A, H * W, 4)
        anchor_boxes = torch.stack(anchor_boxes)
        # 将`H * W`放到前面,合并这些维度。
        anchor_boxes = anchor_boxes.permute(1, 0, 2).contiguous().view(-1, 4)
        anchors_per_fpn_level[level_name] = anchor_boxes

    return anchors_per_fpn_level


@torch.no_grad()
def iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    计算两对边界框张量之间的交并比(IoU)。输入边界框张量必须为XYXY格式。

    参数:
        boxes1: 形状为`(M, 4)`的张量,给出一组边界框坐标。
        boxes2: 形状为`(N, 4)`的张量,给出另一组边界框坐标。

    返回值:
        torch.Tensor
            形状为(M, N)的张量,其中`iou[i, j]`为`boxes1`中第i个框
            与`boxes2`中第j个框之间的IoU。
    """

    ##########################################################################
    # TODO: 在这里实现IoU函数。                                              #
    ##########################################################################
    # Replace "pass" statement with your code
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    
    b1 = boxes1[:, None, :]
    b2 = boxes2[None,: ,:]

    inter_x1 = torch.max(b1[:, :, 0], b2[:, :, 0])
    inter_y1 = torch.max(b1[:, :, 1], b2[:, :, 1])
    inter_x2 = torch.min(b1[:, :, 2], b2[:, :, 2])
    inter_y2 = torch.min(b1[:, :, 3], b2[:, :, 3])

    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter_area = inter_w * inter_h

    union_area = area1[:, None] + area2[None, :] - inter_area
    iou = inter_area / (union_area + 1e-6)
    ##########################################################################
    #                             END OF YOUR CODE                           #
    ##########################################################################
    return iou


@torch.no_grad()
def rcnn_match_anchors_to_gt(
    anchor_boxes: torch.Tensor,
    gt_boxes: torch.Tensor,
    iou_thresholds: Tuple[float, float],
) -> TensorDict:
    """
    将锚框(或RPN proposals)与一组GT框进行匹配。
    与任何GT框有高IoU的锚框被分配为"前景"并与该框匹配,反之亦然。

    注意:此函数不进行批处理。请分别为每张图像的GT框调用。

    参数:
        anchor_boxes: 锚框(或RPN proposals)。三个键的字典,
            组合张量形状为`(N, 4)`,其中`N`是所有FPN级别的总锚框数,
            或一组RPN proposals。
        gt_boxes: 单张图像的GT框,形状为`(M, 5)`的批次,
            包含绝对坐标和类别ID `(x1, y1, x2, y2, C)`。
            在此代码库中,此张量由dataloader直接提供。
        iou_thresholds: (低, 高)IoU阈值的元组,两者都在[0, 1]范围内,
            用于分配前景/背景锚框。
    """

    # 过滤空的GT框:
    gt_boxes = gt_boxes[gt_boxes[:, 4] != -1]

    # 如果没有可用的GT框,将所有锚框匹配到背景并返回。
    if len(gt_boxes) == 0:
        fake_boxes = torch.zeros_like(anchor_boxes) - 1
        fake_class = torch.zeros_like(anchor_boxes[:, [0]]) - 1
        return torch.cat([fake_boxes, fake_class], dim=1)

    # 匹配矩阵 => 锚框(行)和GT框(列)的成对IoU。
    # 学生:此匹配取决于你的IoU实现。
    match_matrix = iou(anchor_boxes, gt_boxes[:, :4])

    # 找到每个锚框匹配的最佳GT实例:
    match_quality, matched_idxs = match_matrix.max(dim=1)
    matched_gt_boxes = gt_boxes[matched_idxs]

    # 将IoU低于阈值的框设置为背景(-1)。
    matched_gt_boxes[match_quality <= iou_thresholds[0]] = -1

    # 将剩余框设置为中性(-1e8)。
    neutral_idxs = (match_quality > iou_thresholds[0]) & (
        match_quality < iou_thresholds[1]
    )
    matched_gt_boxes[neutral_idxs, :] = -1e8
    return matched_gt_boxes


def rcnn_get_deltas_from_anchors(
    anchors: torch.Tensor, gt_boxes: torch.Tensor
) -> torch.Tensor:
    """
    获取将`anchors`变换为`gt_boxes`的边界框回归偏移量。
    这些偏移量将成为边界框回归的GT目标。
    与FCOS不同,偏移量是`(dx, dy, dw, dh)`格式,
    表示锚框中心的偏移量和锚框大小的缩放因子。
    边界框回归仅由前景锚框监督。
    如果GT框是"背景/中性",则偏移量必须为
    `(-1e8, -1e8, -1e8, -1e8)`(一些大的负数)。

    参考Slide 68:
        https://web.eecs.umich.edu/~justincj/slides/eecs498/WI2022/598_WI2022_lecture13.pdf

    参数:
        anchors: 形状为`(N, 4)`的张量,给出XYXY格式的锚框。
        gt_boxes: 形状为`(N, 4)`的张量,给出匹配的GT框。

    返回值:
        torch.Tensor
            形状为`(N, 4)`的张量,给出锚框偏移量。
    """
    ##########################################################################
    # TODO: 实现获取偏移量的逻辑。                               #
    # 记住将"背景/中性"GT框的偏移量设置为-1e8    #
    ##########################################################################
    deltas = None
    # Replace "pass" statement with your code
    w_a = anchors[:, 2] - anchors[:, 0]
    h_a = anchors[:, 3] - anchors[:, 1]
    cx_a = anchors[:, 0] + 0.5 * w_a
    cy_a = anchors[:, 1] + 0.5 * h_a

    w_g = gt_boxes[:, 2] - gt_boxes[:, 0]
    h_g = gt_boxes[:, 3] - gt_boxes[:, 1]
    cx_g = gt_boxes[:, 0] + 0.5 * w_g
    cy_g = gt_boxes[:, 1] + 0.5 * h_g

    dx = (cx_g - cx_a) / w_a
    dy = (cy_g - cy_a) / h_a
    dw = torch.log(w_g/w_a)
    dh = torch.log(h_g/h_a)

    deltas = torch.stack([dx, dy, dw, dh], dim=1)
    is_background = (gt_boxes < 0).any(dim=1)
    deltas[is_background] = -1e8
    ##########################################################################
    #                             END OF YOUR CODE                           #
    ##########################################################################

    return deltas


def rcnn_apply_deltas_to_anchors(
    deltas: torch.Tensor, anchors: torch.Tensor
) -> torch.Tensor:
    """
    在这里实现`rcnn_get_deltas_from_anchors`的逆变换。

    参数:
        deltas: 形状为`(N, 4)`的张量,给出边界框回归偏移量。
        anchors: 形状为`(N, 4)`的张量,给出要应用偏移量的锚框。

    返回值:
        torch.Tensor
            与deltas和locations形状相同的张量,
            给出XYXY格式的结果框。
    """

    # 限制dw和dh,使得它们将8px的框变换后不大于224px。
    # 这对于应用指数时的数值稳定性是必要的。
    scale_clamp = math.log(224 / 8)
    
    # 确保deltas和anchors在同一设备上
    deltas = deltas.to(anchors.device)
    
    deltas[:, 2] = torch.clamp(deltas[:, 2], max=scale_clamp)
    deltas[:, 3] = torch.clamp(deltas[:, 3], max=scale_clamp)

    ##########################################################################
    # TODO: 实现变换逻辑以获取输出框。          #
    ##########################################################################
    output_boxes = None
    # Replace "pass" statement with your code
    p_w = anchors[:, 2] - anchors[:, 0]
    p_h = anchors[:, 3] - anchors[:, 1]
    p_x = anchors[:, 0] + 0.5 * p_w
    p_y = anchors[:, 1] + 0.5 * p_h

    t_x = deltas[:, 0]
    t_y = deltas[:, 1]
    t_dw = deltas[:, 2]
    t_dh = deltas[:, 3]

    
    b_x = p_x + p_w * t_x
    b_y = p_y + p_h * t_y
    b_w = p_w * torch.exp(t_dw)
    b_h = p_h * torch.exp(t_dh)

    x1 = b_x - 0.5 * b_w
    y1 = b_y - 0.5 * b_h
    x2 = b_x + 0.5 * b_w
    y2 = b_y + 0.5 * b_h

    output_boxes = torch.stack([x1, y1, x2, y2], dim=1)


    ##########################################################################
    return output_boxes


@torch.no_grad()
def sample_rpn_training(
    gt_boxes: torch.Tensor, num_samples: int, fg_fraction: float
):
    """
    返回`num_samples`(或更少,如果找不到足够的话)对随机选择的锚框和GT框,
    其中前景不超过`fg_fraction * num_samples`,
    然后尝试用背景锚框填充剩余位置。
    我们将在此采样中忽略"中性"锚框,因为它们不用于训练。

    参数:
        gt_boxes: 形状为`(N, 5)`的张量,给出已与某些锚框匹配的GT框坐标
            (最后一维是GT类别标签)。标签-1表示背景,-1e8表示中性。
        num_samples: 要返回的标签>= -1的总数 Anchor-GT对。
        fg_fraction: 标签值>= 0的被采样数量为
            `min(num_foreground, int(fg_fraction * num_samples))`。
            换句话说,如果没有足够的前景,则用(重复的)背景填充样本。

    返回值:
        fg_idx, bg_idx (Tensor):
            1D索引向量。两者的总长度为`num_samples`或更少。
            使用这些来索引锚框、GT框和模型预测。
    """
    foreground = (gt_boxes[:, 4] >= 0).nonzero().squeeze(1)
    background = (gt_boxes[:, 4] == -1).nonzero().squeeze(1)

    # 防止前景示例不足。
    num_fg = min(int(num_samples * fg_fraction), foreground.numel())
    num_bg = num_samples - num_fg

    # 随机选择正例和负例。
    perm1 = torch.randperm(foreground.numel(), device=foreground.device)[:num_fg]
    perm2 = torch.randperm(background.numel(), device=background.device)[:num_bg]

    fg_idx = foreground[perm1]
    bg_idx = background[perm2]
    return fg_idx, bg_idx


@torch.no_grad()
def mix_gt_with_proposals(
    proposals_per_fpn_level: Dict[str, List[torch.Tensor]], gt_boxes: torch.Tensor
):
    """
    在训练开始时,RPN proposals可能质量较低。
    可能只有很少的proposals与GT框有高IoU。这可能停滞或破坏第二阶段的训练稳定性。
    此函数将GT框与RPN proposals混合以改善训练。
    不同的GT框根据FPN论文的分配规则与不同FPN级别的proposals混合。

    参数:
        proposals_per_fpn_level: 每个FPN级别每张图像的proposals字典,
            与`RPN.forward()`方法的输出相同。
        gt_boxes: 形状为`(B, M, 4 or 5)`的张量,给出批次中每张图像的GT框
            (有或没有GT类别标签,无所谓)。

    返回值:
        proposals_per_fpn_level: 与输入相同,但其中混合了GT框。
    """

    # 为每个样本、每个FPN级别混合ground-truth框。
    # 这无法直接向量化。
    for _idx, _gtb in enumerate(gt_boxes):

        # 过滤空的GT框:
        _gtb = _gtb[_gtb[:, 4] != -1]
        if len(_gtb) == 0:
            continue

        # 计算每个GT框的FPN级别分配。
        # 这遵循FPN论文的公式(1)(k0 = 5)。
        # `level_assn`有形状`(M, )`,为整数,取值为{3,4,5}之一
        _gt_area = (_gtb[:, 2] - _gtb[:, 0]) * (_gtb[:, 3] - _gtb[:, 1])
        level_assn = torch.floor(5 + torch.log2(torch.sqrt(_gt_area) / 224))
        level_assn = torch.clamp(level_assn, min=3, max=5).to(torch.int64)

        for level_name, _props in proposals_per_fpn_level.items():
            _prop = _props[_idx]

            # 获取与该级别尺度匹配的此图像的GT框,并将它们追加到proposals。
            _gt_boxes_fpn_subset = _gtb[level_assn == int(level_name[1])]
            if len(_gt_boxes_fpn_subset) > 0:
                proposals_per_fpn_level[level_name][_idx] = torch.cat(
                    # 移除类别标签,因为proposals没有它:
                    [_prop, _gt_boxes_fpn_subset[:, :4]],
                    dim=0,
                )

    return proposals_per_fpn_level


class RPN(nn.Module):
    """
    区域建议网络:Faster R-CNN检测器的第一阶段。

    这个类将你迄今为止实现的所有内容整合在一起。
    它接收FPN特征作为输入,使用`RPNPredictionNetwork`预测目标性和边界框回归偏移量。
    在训练和推理阶段计算第二阶段的proposal框以及训练期间的损失。
    """

    def __init__(
        self,
        fpn_channels: int,
        stem_channels: List[int],
        batch_size_per_image: int,
        anchor_stride_scale: int = 8,
        anchor_aspect_ratios: List[int] = [0.5, 1.0, 2.0],
        anchor_iou_thresholds: Tuple[int, int] = (0.3, 0.6),
        nms_thresh: float = 0.7,
        pre_nms_topk: int = 400,
        post_nms_topk: int = 100,
    ):
        """
        参数:
            batch_size_per_image: 每张图像要采样的锚框数量。
            nms_thresh: NMS的IoU阈值 - 与FCOS不同,这在训练和推理期间都会使用。
            pre_nms_topk: 在应用NMS之前要选择的top-K proposals数量,每个FPN级别。
                这有助于加速NMS计算。
            post_nms_topk: 应用NMS之后要选择的top-K proposals数量,每个FPN级别。
                NMS显然是类别无关的。

        其他参数的说明见上面的类/函数。
        """
        super().__init__()
        self.pred_net = RPNPredictionNetwork(
            fpn_channels, stem_channels, num_anchors=len(anchor_aspect_ratios)
        )
        # Record all input arguments:
        self.batch_size_per_image = batch_size_per_image
        self.anchor_stride_scale = anchor_stride_scale
        self.anchor_aspect_ratios = anchor_aspect_ratios
        self.anchor_iou_thresholds = anchor_iou_thresholds
        self.nms_thresh = nms_thresh
        self.pre_nms_topk = pre_nms_topk
        self.post_nms_topk = post_nms_topk

    def forward(
        self,
        feats_per_fpn_level: TensorDict,
        strides_per_fpn_level: TensorDict,
        gt_boxes: Optional[torch.Tensor] = None,
    ):
        # 从FPN特征获取batch大小:
        num_images = feats_per_fpn_level["p3"].shape[0]

        ######################################################################
        # TODO: 实现训练前向传播。按以下步骤进行:
        #   1. 将每个级别的FPN特征传递给RPN预测网络。
        #   2. 为所有FPN级别生成锚框。
        #
        # 提示:你已经实现了所有内容,只需要调用适当的函数。
        ######################################################################
        # 可以删除此行:(但保持变量名不变)
        pred_obj_logits, pred_boxreg_deltas, anchors_per_fpn_level = (
            {},
            {},
            None,
        )
        # 用你的代码替换"pass"语句
        shape_per_fpn_level = {}
        for level_name, x in feats_per_fpn_level.items():
            pred_obj_logits[level_name], pred_boxreg_deltas[level_name] = self.pred_net(x)
            shape_per_fpn_level[level_name] = x  # 存储特征图张量，而不是形状元组
        locations_per_fpn_level = get_fpn_location_coords(
            shape_per_fpn_level = shape_per_fpn_level,
            strides_per_fpn_level = strides_per_fpn_level
        )
        anchors_per_fpn_level = generate_fpn_anchors(
            locations_per_fpn_level,
            strides_per_fpn_level,
            stride_scale=self.anchor_stride_scale,
            aspect_ratios=self.anchor_aspect_ratios,
        )   
        ######################################################################
        #                           END OF YOUR CODE                         #
        ######################################################################

        # 我们将在此输出字典中填充三个值 - "proposals",
        # "loss_rpn_box"(仅训练), "loss_rpn_obj"(仅训练)
        output_dict = {}

        # 根据特征大小和步幅获取图像高度和宽度。
        # 我们需要这些来限制proposals(这些应该是(224, 224),但我们避免硬编码)。
        img_h = feats_per_fpn_level["p3"].shape[2] * strides_per_fpn_level["p3"]
        img_w = feats_per_fpn_level["p3"].shape[3] * strides_per_fpn_level["p3"]

        # 学生:在继续此`forward`方法的其余部分之前实现此方法。
        output_dict["proposals"] = self.predict_proposals(
            anchors_per_fpn_level,
            pred_obj_logits,
            pred_boxreg_deltas,
            (img_w, img_h),
        )
        # 在推理时在这里返回 - 不需要损失计算。
        if not self.training:
            return output_dict

        # ... 否则继续损失计算:
        ######################################################################
        # 将生成的锚框与提供的GT框进行匹配。
        # 此函数不进行批处理,所以你可以使用for循环,就像FCOS一样。
        ######################################################################
        # 合并所有FPN级别的锚框 - 我们不需要区分不同级别的框(用于训练)。
        anchor_boxes = self._cat_across_fpn_levels(anchors_per_fpn_level, dim=0)

        # 获取匹配的GT框( B个张量的列表,每个形状为`(H*W*A, 5)`,
        # 表示与锚框匹配的GT框)。填充此列表:
        matched_gt_boxes = []
        # Replace "pass" statement with your code
        for i in range(num_images):
            current_gt = gt_boxes[i]

            matched_gt_i = rcnn_match_anchors_to_gt(anchor_boxes, current_gt, self.anchor_iou_thresholds)
            matched_gt_boxes.append(matched_gt_i)
        ######################################################################
        #                           END OF YOUR CODE                         #
        ######################################################################
        #                           END OF YOUR CODE                         #
        ######################################################################

        # 将所有图像的匹配框合并为`(B, HWA, 5)`张量。
        matched_gt_boxes = torch.stack(matched_gt_boxes, dim=0)

        # 合并所有FPN级别的预测。
        pred_obj_logits = self._cat_across_fpn_levels(pred_obj_logits)
        pred_boxreg_deltas = self._cat_across_fpn_levels(pred_boxreg_deltas)

        if self.training:
            # 重复锚框`batch_size`次,以便与GT框有一一对应。
            anchor_boxes = anchor_boxes.unsqueeze(0).repeat(num_images, 1, 1)
            anchor_boxes = anchor_boxes.contiguous().view(-1, 4)

            # 将`batch_size`和`HWA`折叠为单一维度,这样我们就有了简单的`(-1, 4 or 5)`张量。
            # 这简化了损失计算。
            matched_gt_boxes = matched_gt_boxes.view(-1, 5)
            pred_obj_logits = pred_obj_logits.view(-1)
            pred_boxreg_deltas = pred_boxreg_deltas.view(-1, 4)

            ##################################################################
            # TODO: 计算训练损失。按以下三个步骤进行:
            #   1. 采样一些锚框用于训练。将变量`matched_gt_boxes`传递给
            #      `sample_rpn_training`函数,并使用这些索引获取预测和目标的子集。
            #      RPN采样50-50%的前景/背景锚框,除非没有足够的前景锚框。
            #
            #   2. 计算边界框回归的GT目标(你已经实现了变换函数)。
            #
            #   3. 计算每个采样锚框的目标性和边界框回归损失。
            #      记住将"背景"锚框的边界框损失设为0。
            ##################################################################
            # 可以删除此行:(但保持变量名不变)
            loss_obj, loss_box = None, None
            # 用你的代码替换"pass"语句
            fg_idx, bg_idx = sample_rpn_training(
                matched_gt_boxes,
                self.batch_size_per_image,
                0.5 
            )

            all_idx = torch.cat([fg_idx, bg_idx], dim=0)
            sampled_obj_logits = pred_obj_logits[all_idx]
            # 前景标签为1，背景标签为0（原始标签：前景>=0，背景=-1）
            gt_obj_labels = (matched_gt_boxes[all_idx, 4] >= 0).float()
            loss_obj = F.binary_cross_entropy_with_logits(sampled_obj_logits, gt_obj_labels)
            
            # 计算边界框回归损失
            sampled_anchors = anchor_boxes[all_idx]
            sampled_gt_boxes = matched_gt_boxes[all_idx]
            
            # 计算边界框回归的GT目标
            gt_deltas = rcnn_get_deltas_from_anchors(sampled_anchors, sampled_gt_boxes[:, :4])
            
            # 提取前景锚框的索引
            is_foreground = (gt_obj_labels >= 1)
            
            # 计算边界框回归损失（只对前景锚框）
            if is_foreground.any():
                fg_box_deltas = pred_boxreg_deltas[all_idx[is_foreground]]
                fg_gt_deltas = gt_deltas[is_foreground]
                loss_box = F.smooth_l1_loss(fg_box_deltas, fg_gt_deltas)
            else:
                # 如果没有前景锚框，损失为0
                loss_box = torch.tensor(0.0, device=pred_boxreg_deltas.device)
            ##################################################################
            #                         END OF YOUR CODE                       #
            ##################################################################

            # 汇总损失并按前景+背景锚框数量平均。
            # 在训练代码中,我们只需将这两个损失相加并调用`.backward()`
            total_batch_size = self.batch_size_per_image * num_images
            output_dict["loss_rpn_obj"] = loss_obj.sum() / total_batch_size
            output_dict["loss_rpn_box"] = loss_box.sum() / total_batch_size

        return output_dict

    @torch.no_grad()  # 在此函数中不跟踪梯度。
    def predict_proposals(
        self,
        anchors_per_fpn_level: Dict[str, torch.Tensor],
        pred_obj_logits: Dict[str, torch.Tensor],
        pred_boxreg_deltas: Dict[str, torch.Tensor],
        image_size: Tuple[int, int],  # (width, height)
    ):
        """
        为第二阶段预测一批图像的proposals。
        其他输入参数与`forward`方法中计算的那些相同。
        此方法不应该从除`forward`内部之外的任何地方调用。

        返回值:
            torch.Tensor
                proposals: 形状为`(keep_topk, 4)`的张量,
                给出预测proposals的*绝对*XYXY坐标。
                这些将作为第二阶段的锚框。
        """

        # 在此列表中收集所有FPN级别的proposals。
        proposals_all_levels = {
            level_name: None for level_name, _ in anchors_per_fpn_level.items()
        }
        for level_name in anchors_per_fpn_level.keys():

            # 从单个级别获取锚框和预测。
            level_anchors = anchors_per_fpn_level[level_name]

            # shape: (batch_size, HWA), (batch_size, HWA, 4)
            level_obj_logits = pred_obj_logits[level_name]
            level_boxreg_deltas = pred_boxreg_deltas[level_name]

            # 在此列表中填充每张图像、此FPN级别的proposals。
            level_proposals_per_image = []
            for _batch_idx in range(level_obj_logits.shape[0]):
                ##############################################################
                # TODO: 按顺序执行以下步骤:
                #   1. 使用预测的边界框偏移量将锚框变换为proposal框,
                #      并限制在图像高度和宽度内。
                #   2. 按预测的目标性对所有proposals排序,
                #      并保留`self.pre_nms_topk`个proposals。这加速了我们的NMS计算。
                #      提示:`torch.topk`
                #   3. 应用NMS并保留每张图像、每个级别的`keep_topk_per_level`个proposals。
                #
                # 注意:你的`nms`方法在训练时可能很慢 - 你可以使用
                # `torchvision.ops.nms`,输入参数完全相同,以加速训练。
                # 我们将单独评分你的`nms`实现;如果你不在这里使用它,不会扣分。
                #
                # 注意deltas、锚框和目标性logits有不同的形状,
                # 你需要创建一些中间视图。
                ##############################################################
                # Replace "pass" statement with your code
                W, H = image_size
                proposals_i = rcnn_apply_deltas_to_anchors(
                    level_boxreg_deltas[_batch_idx], level_anchors
                )

                proposals_i[:, [0, 2]] = proposals_i[:, [0, 2]].clamp(min = 0, max = W)
                proposals_i[:, [1, 3]] = proposals_i[:, [1, 3]].clamp(min = 0, max = H)


                scores_i = level_obj_logits[_batch_idx]
                k = min(self.pre_nms_topk, scores_i.shape[0])
                topk_scores, topk_idx = torch.topk(scores_i, k)

                proposals_i = proposals_i[topk_idx]
                scores_i = topk_scores

                keep_idx = torchvision.ops.nms(
                    proposals_i, scores_i, self.nms_thresh
                )
                
                # 确保索引在与proposals_i相同的设备上
                keep_idx = keep_idx.to(proposals_i.device)


                keep_topk_per_level = self.post_nms_topk
                keep_idx = keep_idx[:keep_topk_per_level]
                final_proposals_i = proposals_i[keep_idx]
                level_proposals_per_image.append(final_proposals_i)

                ##############################################################
                #                        END OF YOUR CODE                    #
                ##############################################################

            # 整理来自各张图像的proposals。不要堆叠这些张量,
            # 因为它们可能有不同的形状,某些图像或级别可能少于`post_nms_topk`个proposals。
            # 我们可以填充这些张量但没有必要 - 它们将被第二阶段的
            # `torchvision.ops.roi_align`使用,它操作的是列表而不是批处理张量。
            proposals_all_levels[level_name] = level_proposals_per_image

        return proposals_all_levels

    @staticmethod
    def _cat_across_fpn_levels(
        dict_with_fpn_levels: Dict[str, torch.Tensor], dim: int = 1
    ):
        """
        将FPN级别{"p3", "p4", "p5"}上的字典转换为单一张量。
        值可以是任何东西 - 图像特征批次、GT目标等。
        """
        return torch.cat(list(dict_with_fpn_levels.values()), dim=dim)


class FasterRCNN(nn.Module):
    """
    Faster R-CNN检测器:此模块结合了backbone、RPN和ROI预测器。

    与标准Faster R-CNN不同,我们将使用类别无关的边界框回归
    和Focal Loss进行分类。我们选择这个设计是为了让你重用
    你在FCOS中已经实现的很多概念 - 总体上选择一种损失而不是另一种影响不大。
    """

    def __init__(
        self,
        backbone: nn.Module,
        rpn: nn.Module,
        stem_channels: List[int],
        num_classes: int,
        batch_size_per_image: int,
        roi_size: Tuple[int, int] = (7, 7),
    ):
        super().__init__()
        self.backbone = backbone
        self.rpn = rpn
        self.num_classes = num_classes
        self.roi_size = roi_size
        self.batch_size_per_image = batch_size_per_image

        ######################################################################
        # TODO: 使用`stem_channels`参数创建一个由交替的3x3卷积层和RELU
        # 激活模块组成的stem,就像`FCOSPredictionNetwork`和`RPNPredictionNetwork`一样。
        # 使用与之前TODO相同的步幅、填充和权重初始化。
        #
        # 提示:此stem将应用于RoI对齐的FPN特征。你可以据此决定输入通道数。
        ######################################################################
        # 用以下代码填充这个列表。你可以使用
        # `FCOSPredictionNetwork`的实现作为参考。
        cls_pred = []
        # Replace "pass" statement with your code
        in_ch = backbone.out_channels
        for out_ch in stem_channels:
            conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1)
            nn.init.normal_(conv.weight, mean=0.0, std=0.01)
            nn.init.constant_(conv.bias, 0.0)
            cls_pred.append(conv)
            cls_pred.append(nn.ReLU(inplace=True))
            in_ch = out_ch

        ######################################################################
        # TODO: 在`cls_pred`中添加一个`nn.Flatten`模块,
        # 然后是一个线性层,输出C+1个分类logits(C个类别+背景)。
        # 根据`nn.Flatten`层的输出形状考虑这个线性层的输入大小。
        ######################################################################
        # Replace "pass" statement with your code
        cls_pred.append(nn.Flatten())
        flatten_dim = stem_channels[-1] * roi_size[0] * roi_size[1]
        cls_pred.append(nn.Linear(flatten_dim, num_classes + 1))
        ######################################################################
        #                           END OF YOUR CODE                         #
        ######################################################################

        # 将学生定义的层包装成`nn.Sequential`模块,
        # Faster R-CNN也预测边界框偏移量来"精化"RPN proposals,
        # 为了简单起见我们排除它,并保持RPN proposal框作为最终框。
        self.cls_pred = nn.Sequential(*cls_pred)

    def forward(
        self,
        images: torch.Tensor,
        gt_boxes: Optional[torch.Tensor] = None,
        test_score_thresh: Optional[float] = None,
        test_nms_thresh: Optional[float] = None,
    ):
        """
        详见`FCOS.forward`的文档。
        """

        feats_per_fpn_level = self.backbone(images)
        output_dict = self.rpn(
            feats_per_fpn_level, self.backbone.fpn_strides, gt_boxes
        )
        proposals_per_fpn_level = output_dict["proposals"]

        # 将GT框与proposals混合。这是稳定训练所必需的,
        # 因为RPN proposals在前几次迭代中可能很差。
        # 此外,为什么要浪费GT框的良好监督信号用于第二阶段呢?
        if self.training:
            proposals_per_fpn_level = mix_gt_with_proposals(
                proposals_per_fpn_level, gt_boxes
            )

        # 从FPN特征获取batch大小:
        num_images = feats_per_fpn_level["p3"].shape[0]

        # 使用FPN特征和proposal框执行RoI-align。
        roi_feats_per_fpn_level = {
            level_name: None for level_name in feats_per_fpn_level.keys()
        }
        # 从所有级别获取RPN proposals。
        for level_name in feats_per_fpn_level.keys():
            ##################################################################
            # TODO: 调用`torchvision.ops.roi_align`。参见其文档以正确格式化输入参数。
            # 使用`aligned=True`
            ##################################################################
            level_feats = feats_per_fpn_level[level_name]
            level_props = output_dict["proposals"][level_name]
            level_stride = self.backbone.fpn_strides[level_name]

            # Replace "pass" statement with your code
            # 构建roi_align需要的boxes列表，格式为列表中每个元素是(num_props, 4)
            roi_boxes = []
            for img_idx in range(num_images):
                props_i = level_props[img_idx]
                # 添加batch索引列
                batch_idx_col = torch.full(
                    (props_i.shape[0], 1), img_idx,
                    dtype=props_i.dtype, device=props_i.device
                )
                roi_boxes.append(torch.cat([batch_idx_col, props_i], dim=1))
            roi_boxes = torch.cat(roi_boxes, dim=0)

            roi_feats = torchvision.ops.roi_align(
                level_feats,
                roi_boxes,
                output_size=self.roi_size,
                spatial_scale=1.0 / level_stride,
                aligned=True,
            )
            ##################################################################
            #                         END OF YOUR CODE                       #
            ##################################################################

            roi_feats_per_fpn_level[level_name] = roi_feats

        # 跨FPN级别合并ROI特征,对proposals做同样的处理。
        # shape: (batch_size * total_proposals, fpn_channels, roi_h, roi_w)
        roi_feats = self._cat_across_fpn_levels(roi_feats_per_fpn_level, dim=0)

        # 获取所有ROI特征的分类logits。
        # shape: (batch_size * total_proposals, num_classes)
        pred_cls_logits = self.cls_pred(roi_feats)

        if not self.training:
            # 在推理期间,只需转到此方法并跳过前向传播的其余部分。Batch大小必须为1!
            # fmt: off
            return self.inference(
                images,
                proposals_per_fpn_level,
                pred_cls_logits,
                test_score_thresh=test_score_thresh,
                test_nms_thresh=test_nms_thresh,
            )
            # fmt: on

        ######################################################################
        # 将RPN proposals与提供的GT框进行匹配,并追加到`matched_gt_boxes`。
        # 使用`rcnn_match_anchors_to_gt`,阈值为IoU > 0.5表示前景,否则为背景。
        # 第二阶段没有中性的proposals。
        ######################################################################
        matched_gt_boxes = []
        for _idx in range(len(gt_boxes)):
            # 从这个张量列表字典中获取每张图像的proposals。
            proposals_per_fpn_level_per_image = {
                level_name: prop[_idx]
                for level_name, prop in output_dict["proposals"].items()
            }
            proposals_per_image = self._cat_across_fpn_levels(
                proposals_per_fpn_level_per_image, dim=0
            )
            gt_boxes_per_image = gt_boxes[_idx]
            # Replace "pass" statement with your code
            matched_i = rcnn_match_anchors_to_gt(
                proposals_per_image, gt_boxes_per_image, (0.5, 0.5)
            )
            matched_gt_boxes.append(matched_i)
        ######################################################################
        #                           END OF YOUR CODE                         #
        ######################################################################

        # 合并所有FPN级别的预测和GT。
        matched_gt_boxes = torch.cat(matched_gt_boxes, dim=0)

        ######################################################################
        # TODO: 训练分类器头。按以下步骤顺序进行:
        #   1. 采样一些RPN proposals,就像你采样50-50%的锚框来训练RPN目标性分类器一样。
        #      但这次,采样使得约25%的RPN proposals是前景,其余是背景。
        #      Faster R-CNN在Focal Loss发表之前进行了这种加权采样来处理类别不平衡。
        #
        #   2. 使用这些索引从`matched_gt_boxes`获取GT类别标签,
        #      并获取分类器预测的相应logits。
        #
        #   3. 计算交叉熵损失 - 使用`F.cross_entropy`,参见PyTorch网站上的API文档。
        #      由于背景ID = -1,你可以将类别标签偏移+1,
        #      使得背景ID = 0,其他VC类别ID为(1-20)。
        #   确保在推理时反向偏移,以便模型预测VOC ID(0-19)。
        ######################################################################
        # 可以删除此行:(但保持变量名不变)
        loss_cls = None
        # Replace "pass" statement with your code
        fg_idx, bg_idx = sample_rpn_training(
            matched_gt_boxes, self.batch_size_per_image, 0.25
        )
        all_idx = torch.cat([fg_idx, bg_idx], dim=0)

        # 获取GT类别标签并偏移+1（背景从-1变为0，类别从0-19变为1-20）
        gt_classes = matched_gt_boxes[all_idx, 4].long() + 1
        # 背景标签应该是0
        gt_classes = gt_classes.clamp(min=0)

        sampled_logits = pred_cls_logits[all_idx]
        loss_cls = F.cross_entropy(sampled_logits, gt_classes)
        ######################################################################
        #                           END OF YOUR CODE                         #
        ######################################################################
        return {
            "loss_rpn_obj": output_dict["loss_rpn_obj"],
            "loss_rpn_box": output_dict["loss_rpn_box"],
            "loss_cls": loss_cls,
        }

    @staticmethod
    def _cat_across_fpn_levels(
        dict_with_fpn_levels: Dict[str, torch.Tensor], dim: int = 1
    ):
        """
        将FPN级别{"p3", "p4", "p5"}上的字典转换为单一张量。
        值可以是任何东西 - 图像特征批次、GT目标等。
        """
        return torch.cat(list(dict_with_fpn_levels.values()), dim=dim)

    def inference(
        self,
        images: torch.Tensor,
        proposals: torch.Tensor,
        pred_cls_logits: torch.Tensor,
        test_score_thresh: float,
        test_nms_thresh: float,
    ):
        """
        对单个输入图像(batch大小 = 1)运行推理。
        其他输入参数与`forward`方法中计算的那些相同。
        此方法不应该从除`forward`内部之外的任何地方调用。

        返回值:
            三个张量:
                - pred_boxes: 形状为`(N, 4)`的张量,给出预测框的*绝对*XYXY坐标。

                - pred_classes: 形状为`(N, )`的张量,给出这些框的预测类别标签
                  (`num_classes`标签之一)。确保没有背景预测(-1)。

                - pred_scores: 形状为`(N, )`的张量,给出预测的置信度分数。
        """

        # Faster R-CNN的第二阶段推理非常简单:
        # 合并所有FPN级别的proposals并执行*类别特定的NMS*。
        # 如果我们通过预测边界框回归偏移量进一步精化RPN proposals,
        # 这里会有更多步骤。

        # 使用`[0]`移除batch维度。
        proposals = {level_name: prop[0] for level_name, prop in proposals.items()}
        pred_boxes = self._cat_across_fpn_levels(proposals, dim=0)

        ######################################################################
        # Faster R-CNN推理,按以下步骤顺序进行:
        #   1. 获取每个框的最置信预测类别和分数。
        #      注意,任何类别(包括背景)的"分数"是其应用C+1 softmax后的概率。
        #
        #   2. 只保留置信度分数高于参数中提供的阈值的预测。
        #
        # 注意:`pred_classes`可能包含背景作为ID = 0(基于分类器在`forward`中的监督方式)。
        # 记住要偏移预测的ID,使模型输出20个VOC类别的ID(0-19)。
        ######################################################################
        pred_scores, pred_classes = None, None
        # Replace "pass" statement with your code
        # 应用softmax获取概率
        probs = F.softmax(pred_cls_logits, dim=1)
        # 排除背景类(index 0)，只取前景类
        pred_scores, pred_classes = probs[:, 1:].max(dim=1)
        # pred_classes现在是0-indexed的VOC类别ID (0-19)

        # 过滤低置信度预测
        keep_mask = pred_scores > test_score_thresh
        pred_scores = pred_scores[keep_mask]
        pred_classes = pred_classes[keep_mask]
        pred_boxes = pred_boxes[keep_mask]
        ######################################################################
        #                            END OF YOUR CODE                        #
        ######################################################################

        # 学生:此行取决于你的NMS实现。
        keep = class_spec_nms(
            pred_boxes, pred_scores, pred_classes, iou_threshold=test_nms_thresh
        )
        pred_boxes = pred_boxes[keep]
        pred_classes = pred_classes[keep]
        pred_scores = pred_scores[keep]
        return pred_boxes, pred_classes, pred_scores
