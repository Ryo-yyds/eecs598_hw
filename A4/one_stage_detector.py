import math
from typing import Dict, List, Optional

import torch
from a4_helper import *
from common import DetectorBackboneWithFPN, class_spec_nms, get_fpn_location_coords
from torch import nn
from torch.nn import functional as F
from torch.utils.data._utils.collate import default_collate
from torchvision.ops import sigmoid_focal_loss

# Short hand type notation:
TensorDict = Dict[str, torch.Tensor]


def hello_one_stage_detector():
    print("Hello from one_stage_detector.py!")


class FCOSPredictionNetwork(nn.Module):
    """
    FCOS预测网络，接受来自不同级别的FPN特征图，
    并在每个位置进行三个预测：边界框、类别ID和中心度。
    该模块包含卷积层的"stem"，以及每个预测的最终层。
    有关可视化描述，请参阅FCOS论文中的图2（右侧）：https://arxiv.org/abs/1904.01355

    我们将使用来自FPN级别(P3, P4, P5)的特征图，排除(P6, P7)。
    """

    def __init__(
        self, num_classes: int, in_channels: int, stem_channels: List[int]
    ):
        """
        参数:
            num_classes: 用于分类的对象类别数量。
            in_channels: 输入特征图中的通道数。该值
                与FPN的输出通道相同，因为头部直接
                对它们进行操作。
            stem_channels: 整数列表，给出stem层中每个卷积层的输出通道数。
        """
        super().__init__()
        self.num_classes = num_classes

        ######################################################################
        # TODO: 创建一个由交替的3x3卷积层和RELU激活模块组成的stem。
        # 注意，类别和边界框有两个单独的stem。边界框回归和中心度的预测层
        # 对`stem_box`的输出进行操作。
        # 再次查看FCOS图；两个stem是相同的。
        #
        # 使用`in_channels`和`stem_channels`创建这些层，
        # 上面的文档字符串告诉您它们的含义。初始化每个卷积层的权重
        # 来自均值为0、标准差为0.01的正态分布，所有偏置为零。
        # 使用卷积步长=1和零填充，使输入特征的大小保持不变：
        # 记住我们需要在特征图的每个位置进行预测，我们不应该"丢失"任何位置。
        ######################################################################
        # Fill these.
        stem_cls = []
        stem_box = []
        # Replace "pass" statement with your code
        cur_channels = in_channels
        for out_channels in stem_channels:
            cls_conv = nn.Conv2d(cur_channels, out_channels, kernel_size=3, stride=1, padding=1)
            
            nn.init.normal_(cls_conv.weight,std=0.01)
            nn.init.constant_(cls_conv.bias, 0)

            stem_cls.append(cls_conv)
            stem_cls.append(nn.ReLU(inplace=True))
            box_conv = nn.Conv2d(cur_channels, out_channels, kernel_size=3, stride=1, padding=1)
            
            nn.init.normal_(box_conv.weight,std=0.01)
            nn.init.constant_(box_conv.bias, 0)
            
            stem_box.append(box_conv)
            stem_box.append(nn.ReLU(inplace=True))
            cur_channels = out_channels
            
       
            
        # Wrap the layers defined by student into a `nn.Sequential` module:
        self.stem_cls = nn.Sequential(*stem_cls)
        self.stem_box = nn.Sequential(*stem_box)

        ######################################################################
        # TODO: 创建三个3x3卷积层，分别预测特征图每个位置的三个内容：
        #     1. 对象类别对数（`num_classes`个输出）
        #     2. 边界框回归delta（4个输出：来自位置的LTRB delta）
        #     3. 中心度对数（1个输出）
        #
        # 类别概率和实际中心度通过对这些对数应用sigmoid激活获得。
        # 然而，不要在此处初始化这些模块。
        # 该模块应始终输出对数；PyTorch损失函数对对数有数值稳定的实现。
        # 在推理期间，通过应用sigmoid将对数转换为概率，
        # 但这是在该模块外部完成的。
        #
        ######################################################################

        # 用你的代码替换这些行，保持变量名不变。
        self.cls_logits = nn.Conv2d(stem_channels[-1], num_classes, 3, padding=1)
        self.box_pred = nn.Conv2d(stem_channels[-1], 4, 3, padding=1)
        self.ctr_pred = nn.Conv2d(stem_channels[-1], 1, 3, padding=1)

        for layer in [self.cls_logits, self.box_pred, self.ctr_pred]:
            nn.init.normal_(layer.weight,std=0.01)
            nn.init.constant_(layer.bias, 0)
        
        ######################################################################
        #                           代码结束                                 #
        ######################################################################

        # 覆盖：在`pred_cls`中使用负偏置以提高训练稳定性。
        # 没有这一点，训练很可能会发散。
        # 学生：你不需要了解为什么需要这样做的细节。
        nn.init.constant_(self.cls_logits.bias, -math.log(99))

    def forward(self, feats_per_fpn_level: TensorDict) -> List[TensorDict]:
        """
        接收FPN特征图并在每个位置预测所需的输出（如上文所述）。
        格式化它们，使通道位于最后一个维度，并且将(H, W)展平（通道在最后便于计算损失和执行推理）。

        参数:
            feats_per_fpn_level: 来自FPN的特征，键为{"p3", "p4", "p5"}。
                每个张量的形状为`(batch_size, fpn_channels, H, W)`。
                对于输入(224, 224)的图像，(p3, p4, p5)的H = W分别为(28, 14, 7)。

        返回值:
            字典列表，每个字典包含键{"p3", "p4", "p5"}:
            1. 分类对数: `(batch_size, H * W, num_classes)`.
            2. 边界框回归 delta: `(batch_size, H * W, 4)`
            3. 中心度对数:     `(batch_size, H * W, 1)`
        """

        ######################################################################
        # TODO: 遍历每个FPN特征图并使用上面定义的层获取预测。
        # 记住，边界框回归和中心度的预测层将对`stem_box`的输出进行操作，
        # 而分类层则单独对`stem_cls`进行操作。
        #
        # 注意: 原始FCOS模型对中心度和分类使用共享的stem。
        # 最近的后续论文通常将中心度和边界框回归预测器放在一个共享的stem上，
        # 我们在这里遵循这种做法。
        #
        # 不要对分类和中心度对数应用sigmoid。
        ######################################################################
        # 用键{"p3", "p4", "p5"}填充这些，与输入字典相同。
        class_logits = {}
        boxreg_deltas = {}
        centerness_logits = {}

        # 用你的代码替换"pass"语句
        for level_name, x in feats_per_fpn_level.items():
            cls_stem = self.stem_cls(x)
            cls_pre = self.cls_logits(cls_stem)
            box_stem = self.stem_box(x)
            box_pre = self.box_pred(box_stem)
            ctr_pre = self.ctr_pred(box_stem)

            B,_,H,W = cls_pre.shape
            class_logits[level_name] = cls_pre.permute(0,2,3,1).reshape(B,-1,self.num_classes)
            boxreg_deltas[level_name] = box_pre.permute(0,2,3,1).reshape(B,-1,4)
            centerness_logits[level_name] = ctr_pre.permute(0,2,3,1).reshape(B,-1,1)
        
        ######################################################################
        #                           END OF YOUR CODE                         #
        ######################################################################

        return [class_logits, boxreg_deltas, centerness_logits]


@torch.no_grad()
def fcos_match_locations_to_gt(
    locations_per_fpn_level: TensorDict,
    strides_per_fpn_level: Dict[str, int],
    gt_boxes: torch.Tensor,
) -> TensorDict:
    """
    将FPN特征位置的中心与输入图像的一组GT边界框进行匹配。
    由于我们的模型在每个FPN特征图位置进行预测，我们必须用适当的GT框对其进行监督。
    图像中有多个GT框，因此FCOS有一套启发式方法来将中心分配给GT，我们在此实现。

    注意：此函数不是批处理的。请为每个GT框批次单独调用。

    参数:
        locations_per_fpn_level: FPN不同级别(p3, p4, p5)的中心，
            已经投影到输入图像维度的绝对坐标。
            三个键的字典：(p3, p4, p5)，给出形状为`(H * W, 2)`的张量，
            其中H = W是特征图的大小。
        strides_per_fpn_level: 与上述相同键的字典，每个键对应一个整数值，
            给出相应FPN级别的步长。
            有关更多详细信息，请参见`common.py`。
        gt_boxes: 单个图像的GT框，一批`(M, 5)`框，
            具有绝对坐标和类别ID `(x1, y1, x2, y2, C)`。
            在此代码库中，此张量由数据加载器直接提供。

    返回值:
        Dict[str, torch.Tensor]
            与`shape_per_fpn_level`具有相同键的字典，
            值为形状为`(N, 5)`的GT框张量，每个中心一个。
            它们是M个输入框之一，或者是一个称为"背景"的虚拟框，
            即`(-1, -1, -1, -1, -1)`。背景表示该中心不属于任何对象。
    """

    matched_gt_boxes = {
        level_name: None for level_name in locations_per_fpn_level.keys()
    }

    # 对每个FPN级别单独进行此匹配。
    for level_name, centers in locations_per_fpn_level.items():

        # 获取此FPN级别的步长。
        stride = strides_per_fpn_level[level_name]
        centers = centers.to(gt_boxes.device)
        x, y = centers.unsqueeze(dim=2).unbind(dim=1)
        x0, y0, x1, y1 = gt_boxes[:, :4].unsqueeze(dim=0).unbind(dim=2)
        pairwise_dist = torch.stack([x - x0, y - y0, x1 - x, y1 - y], dim=2)

        # 每个特征中心与GT框边缘之间的成对距离：
        # 形状：(num_gt_boxes, num_centers_this_level, 4)
        pairwise_dist = pairwise_dist.permute(1, 0, 2)

        # 原始FCOS锚点匹配规则：锚点必须在GT内部。
        match_matrix = pairwise_dist.min(dim=2).values > 0

        # FCOS中的多级锚点匹配：每个锚点只负责特定的尺度范围。
        # 确定限制目标的上下界。
        pairwise_dist = pairwise_dist.max(dim=2).values

        lower_bound = stride * 4 if level_name != "p3" else 0
        upper_bound = stride * 8 if level_name != "p5" else float("inf")
        match_matrix &= (pairwise_dist > lower_bound) & (
            pairwise_dist < upper_bound
        )

        # 如果有多个GT匹配，匹配面积最小的GT框。
        gt_areas = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (
            gt_boxes[:, 3] - gt_boxes[:, 1]
        )

        # 使用匹配质量矩阵获取匹配及其标签。
        match_matrix = match_matrix.to(torch.float32)
        match_matrix *= 1e8 - gt_areas[:, None]

        # 为每个锚点找到匹配的 ground-truth 实例（未匹配 = -1）。
        match_quality, matched_idxs = match_matrix.max(dim=0)
        matched_idxs[match_quality < 1e-5] = -1

        # 标签为0的锚点被视为背景。
        matched_boxes_this_level = gt_boxes[matched_idxs.clip(min=0)]
        matched_boxes_this_level[matched_idxs < 0, :] = -1

        matched_gt_boxes[level_name] = matched_boxes_this_level

    return matched_gt_boxes


def fcos_get_deltas_from_locations(
    locations: torch.Tensor, gt_boxes: torch.Tensor, stride: int
) -> torch.Tensor:
    """
    计算从特征位置到GT框边缘的距离。这些距离
    被称为"delta" - `(left, top, right, bottom)`或简称为`LTRB`。
    特征位置和GT框以绝对图像坐标给出。

    这些delta被用作训练FCOS执行边界框回归
    和中心度回归的目标。它们必须通过FPN
    特征图的步长进行"归一化"（特征位置是从该特征图计算的，
    参见函数`get_fpn_location_coords`）。
    如果GT框是"背景"，则delta必须为`(-1, -1, -1, -1)`。

    注意：此转换函数不应要求GT类别标签。
    您的实现必须适用于GT框为`(N, 4)`或`(N, 5)`张量的情况 -
    分别不带或带类别标签。您可以假设所有
    背景框将是`(-1, -1, -1, -1)`或`(-1, -1, -1, -1, -1)`。

    参数:
        locations: 形状为`(N, 2)`的张量，给出`(xc, yc)`特征位置。
        gt_boxes: 形状为`(N, 4或5)`的张量，给出GT框。
        stride: FPN特征图的步长。

    返回值:
        torch.Tensor
            形状为`(N, 4)`的张量，给出从特征位置开始的delta，
            由特征步长归一化。
    """
    ##########################################################################
    # TODO: 实现从特征位置获取delta的逻辑。                                #
    ##########################################################################
    # 将此设置为形状为(N, 4)的张量，给出从位置到GT框边缘的delta（左，上，右，下），
    # 由FPN步长归一化。
    deltas = None

    # 用你的代码替换"pass"语句
    xc, yc = locations[:, 0], locations[:,1]
    x1, y1, x2, y2 = gt_boxes[:, 0], gt_boxes[:,1], gt_boxes[:,2], gt_boxes[:,3]
    xc = xc.to(x1.device)
    yc = yc.to(x1.device)
  
    l = (xc - x1) / stride
    t = (yc - y1) / stride
    r = (x2 - xc) / stride
    b = (y2 - yc) / stride
    deltas = torch.stack([l, t, r, b], dim=1)

    is_background = (gt_boxes[:, 0] == -1)
    deltas[is_background] = -1.0
    ##########################################################################
    #                             代码结束                                   #
    ##########################################################################
    return deltas


def fcos_apply_deltas_to_locations(
    deltas: torch.Tensor, locations: torch.Tensor, stride: int
) -> torch.Tensor:
    """
    在此实现`fcos_get_deltas_from_locations`的逆操作：

    给定边缘delta（左，上，右，下）和FPN的特征位置，
    通过在位置上应用delta来获取生成的边界框坐标。
    此方法用于FCOS中的推理：delta是模型的输出，
    将它们应用到锚点上将给我们最终的框预测。

    回想在上面的方法中，我们需要通过特征步长归一化delta。
    同样，在将输入delta应用到位置之前，我们必须用特征步长对其进行反归一化，
    因为给定的输入位置已经是图像维度中的绝对坐标。

    参数:
        deltas: 形状为`(N, 4)`的张量，给出要应用到位置的边缘delta。
        locations: 要应用delta的位置。形状：`(N, 2)`
        stride: FPN特征图的步长。

    返回值:
        torch.Tensor
            与delta和位置相同的形状，给出生成的框的坐标`(x1, y1, x2, y2)`，
            在图像维度中是绝对的。
    """
    ##########################################################################
    # TODO: 实现获取框的转换逻辑。                                           #
    #                                                                        #
    # 注意：模型预测的delta可能为负，这在我们的用例中是无效的，              #
    # 因为特征中心必须位于最终框的内部。确保将它们裁剪为零。               #
    ##########################################################################
    # 用你的代码替换"pass"语句
    # 将 deltas 限制在 0 以上
    deltas = torch.clamp(deltas, min=0)
    
    l, t, r, b = deltas[:, 0], deltas[:, 1], deltas[:, 2], deltas[:, 3]
    xc, yc = locations[:, 0], locations[:, 1]
    x1 = xc - l * stride
    y1 = yc - t * stride
    x2 = xc + r * stride
    y2 = yc + b * stride
    output_boxes = torch.stack([x1, y1, x2, y2], dim = 1)
    ##########################################################################
    #                             代码结束                                   #
    ##########################################################################

    return output_boxes


def fcos_make_centerness_targets(deltas: torch.Tensor):
    """
    给定GT框的LTRB delta，计算用于监督中心度回归预测器的GT目标。
    有关delta如何计算，请参见`fcos_get_deltas_from_locations`。
    如果GT框是"背景" => delta为`(-1, -1, -1, -1)`，则中心度应为`-1`。

    作为参考，中心度方程可在FCOS论文中找到：
    https://arxiv.org/abs/1904.01355（方程3）。

    参数:
        deltas: 形状为`(N, 4)`的张量，给出GT框的LTRB delta。

    返回值:
        torch.Tensor
            形状为`(N, )`的张量，给出中心度回归目标。
    """
    ##########################################################################
    # TODO: 实现中心度计算逻辑。                                            #
    ##########################################################################
    centerness = None
    # 用你的代码替换"pass"语句

    l, t, r, b = deltas[:, 0], deltas[:, 1], deltas[:, 2], deltas[:, 3]
    l = l.clamp(min=0)
    t = t.clamp(min=0)
    r = r.clamp(min=0)
    b = b.clamp(min=0)
    centerness = (torch.minimum(l, r) * torch.minimum(t, b)) / ((torch.maximum(l, r) * torch.maximum(t, b)) + 0.000001)
    centerness = centerness.sqrt()
    is_background = (deltas[:, 0] == -1)
    centerness[is_background] = -1.0
    ##########################################################################
    #                             代码结束                                   #
    ##########################################################################

    return centerness


class FCOS(nn.Module):
    """
    FCOS: 全卷积单阶段检测器

    此类将您到目前为止实现的所有内容整合在一起。它包含一个
    带有FPN的主干网络和预测层（头部）。它在训练期间计算损失，
    在推理期间预测边界框。
    """

    def __init__(
        self, num_classes: int, fpn_channels: int, stem_channels: List[int]
    ):
        super().__init__()
        self.num_classes = num_classes

        ######################################################################
        # TODO: 使用参数初始化主干网络和预测网络。                          #
        ######################################################################
        # 可以删除这两行：（但保持变量名不变）
        self.backbone = None
        self.pred_net = None
        # 用你的代码替换"pass"语句
        self.backbone = DetectorBackboneWithFPN(fpn_channels)
        self.pred_net = FCOSPredictionNetwork(num_classes, fpn_channels, stem_channels)

        ######################################################################
        #                           代码结束                                 #
        ######################################################################

        # 训练损失的平均因子；前景位置的指数移动平均。
        # 学生：在实现损失时，参见其在`forward`中的使用。
        self._normalizer = 150  # 每张图像

    def forward(
        self,
        images: torch.Tensor,
        gt_boxes: Optional[torch.Tensor] = None,
        test_score_thresh: Optional[float] = None,
        test_nms_thresh: Optional[float] = None,
    ):
        """
        参数:
            images: 图像批次，形状为`(B, C, H, W)`的张量。
            gt_boxes: 训练框批次，形状为`(B, N, 5)`的张量。
                `gt_boxes[i, j] = (x1, y1, x2, y2, C)`给出关于
                `images[i]`中第`j`个对象的信息。框的左上角
                位置是`(x1, y1)`，右下角位置是`(x2, x2)`。
                这些坐标在`[H, W]`中是实数值。`C`是一个整数，
                给出此边界框的类别标签。在推理期间不提供。
            test_score_thresh: 在推理期间，丢弃置信度分数低于此值的预测。
                在训练期间被忽略。
            test_nms_thresh: 推理期间NMS的IoU阈值。在训练期间被忽略。

        返回值:
            训练期间的损失和推理期间的预测。
        """

        ######################################################################
        # TODO: 通过主干网络、FPN和预测头部处理图像，                    #
        # 以在每个FPN位置获得模型预测。                                     #
        # 获取键为{"p3", "p4", "p5"}的字典，给出预测的类别对数、        #
        # delta和中心度。                                                    #
        ######################################################################
        # 可以删除这行：（但保持变量名不变）
        pred_cls_logits, pred_boxreg_deltas, pred_ctr_logits = None, None, None
        # 用你的代码替换"pass"语句
        fpn_feats = self.backbone(images)
        pred_cls_logits, pred_boxreg_deltas, pred_ctr_logits = self.pred_net(fpn_feats)

        ######################################################################
        # TODO: 获取FPN级别中每个位置的绝对坐标`(xc, yc)`。
        #
        # 提示：你已经实现了所有内容，只需要正确调用函数。
        ######################################################################
        # 可以删除这行：（但保持变量名不变）
        locations_per_fpn_level = None
        # 用你的代码替换"pass"语句
        # 构建shape_per_fpn_level字典，值为特征形状元组
        shape_per_fpn_level = {}
        for level_name, feat in fpn_feats.items():
            shape_per_fpn_level[level_name] = feat.shape
        locations_per_fpn_level = get_fpn_location_coords(
            shape_per_fpn_level, self.backbone.fpn_strides
        )
        ######################################################################
        #                           代码结束                                 #
        ######################################################################

        if not self.training:
            # 在推理期间，直接调用此方法并跳过前向传递的其余部分。
            # fmt: off
            return self.inference(
                images, locations_per_fpn_level,
                pred_cls_logits, pred_boxreg_deltas, pred_ctr_logits,
                test_score_thresh=test_score_thresh,
                test_nms_thresh=test_nms_thresh,
            )
            # fmt: on

        ######################################################################
        # TODO: 将ground-truth框分配给特征位置。我们在`fcos_match_locations_to_gt`中实现了这一点。
        # 此操作不是批处理的，因此请对批次中的每个GT框单独调用。
        ######################################################################
        # 键为{"p3", "p4", "p5"}的字典列表，给出每个FPN级别、每张图像的位置匹配框。
        # 填充此列表：
        matched_gt_boxes = []
        # 用你的代码替换"pass"语句
        batch_size = gt_boxes.shape[0]
        for i in range(batch_size):
            matched_gt_i = fcos_match_locations_to_gt(
                locations_per_fpn_level, self.backbone.fpn_strides, gt_boxes[i]
            )
            matched_gt_boxes.append(matched_gt_i)

        # 计算这些匹配框的GT delta。结构与上面的`matched_gt_boxes`相似。
        # 填充此列表：
        matched_gt_deltas = []
        # 用你的代码替换"pass"语句
        for i in range(batch_size):
            matched_gt_i = matched_gt_boxes[i]
            matched_delta_i = {}
            for level_name, matched_boxes in matched_gt_i.items():
                stride = self.backbone.fpn_strides[level_name]
                locations = locations_per_fpn_level[level_name]
                deltas = fcos_get_deltas_from_locations(locations, matched_boxes, stride)
                matched_delta_i[level_name] = deltas
            matched_gt_deltas.append(matched_delta_i)
        
        ######################################################################
        #                           代码结束                                 #
        ######################################################################

        # 将字典列表整理为批处理张量的字典。
        # 这些是键为{"p3", "p4", "p5"}的字典，值为
        # 形状为(batch_size, locations_per_fpn_level, 5 or 4)的张量
        matched_gt_boxes = default_collate(matched_gt_boxes)
        matched_gt_deltas = default_collate(matched_gt_deltas)

        # 组合来自所有FPN级别的预测和GT。
        # 形状：(batch_size, num_locations_across_fpn_levels, ...)
        matched_gt_boxes = self._cat_across_fpn_levels(matched_gt_boxes)
        matched_gt_deltas = self._cat_across_fpn_levels(matched_gt_deltas)
        pred_cls_logits = self._cat_across_fpn_levels(pred_cls_logits)
        pred_boxreg_deltas = self._cat_across_fpn_levels(pred_boxreg_deltas)
        pred_ctr_logits = self._cat_across_fpn_levels(pred_ctr_logits)

        # 通过正位置的数量执行归一化器的EMA更新。
        num_pos_locations = (matched_gt_boxes[:, :, 4] != -1).sum()
        pos_loc_per_image = num_pos_locations.item() / images.shape[0]
        self._normalizer = 0.9 * self._normalizer + 0.1 * pos_loc_per_image

        #######################################################################
        # TODO: 计算每个位置的分类、边界框回归和中心度损失。
        # 记住将"背景"位置的边界框/中心度损失设置为零。
        ######################################################################
        # 可以删除这行：（但保持变量名不变）
        fg_mask = (matched_gt_boxes[:, :, 4] != -1)
        
        gt_cls = matched_gt_boxes[fg_mask][:, 4].long()
        loss_cls = F.cross_entropy(pred_cls_logits[fg_mask], gt_cls, reduction='none')
        
        loss_box = F.l1_loss(pred_boxreg_deltas[fg_mask], matched_gt_deltas[fg_mask], reduction='none')
        
        centerness_targets = fcos_make_centerness_targets(matched_gt_deltas[fg_mask])
        loss_ctr = F.binary_cross_entropy_with_logits(pred_ctr_logits[fg_mask].squeeze(-1), centerness_targets, reduction='none')
        ######################################################################
        #                            代码结束                                 #
        ######################################################################
        # 对所有位置求和，并按前景位置的EMA进行平均。
        # 在训练代码中，我们简单地将这三个相加并调用`.backward()`
        return {
            "loss_cls": loss_cls.sum() / (self._normalizer * images.shape[0]),
            "loss_box": loss_box.sum() / (self._normalizer * images.shape[0]),
            "loss_ctr": loss_ctr.sum() / (self._normalizer * images.shape[0]),
        }

    @staticmethod
    def _cat_across_fpn_levels(
        dict_with_fpn_levels: Dict[str, torch.Tensor], dim: int = 1
    ):
        """
        将跨FPN级别{"p3", "p4", "p5"}的张量字典转换为
        单个张量。值可以是任何东西 - 图像特征批次、
        GT目标等。
        """

        return torch.cat(list(dict_with_fpn_levels.values()), dim=dim)

    def inference(
        self,
        images: torch.Tensor,
        locations_per_fpn_level: Dict[str, torch.Tensor],
        pred_cls_logits: Dict[str, torch.Tensor],
        pred_boxreg_deltas: Dict[str, torch.Tensor],
        pred_ctr_logits: Dict[str, torch.Tensor],
        test_score_thresh: float = 0.3,
        test_nms_thresh: float = 0.5,
    ):
        """
        对单个输入图像（批次大小=1）运行推理。其他输入
        参数与在`forward`方法中计算的相同。此方法
        不应从`forward`内部以外的任何地方调用。

        返回值:
            三个张量：
                - pred_boxes: 形状为`(N, 4)`的张量，给出预测框的*绝对* XYXY坐标。

                - pred_classes: 形状为`(N, )`的张量，给出这些框的预测类别标签
                  （`num_classes`标签之一）。确保没有背景预测（-1）。

                - pred_scores: 形状为`(N, )`的张量，给出预测的置信度分数：
                  这些值是`sqrt(class_prob * ctrness)`，其中class_prob和ctrness是通过
                  对相应的对数应用sigmoid获得的。
        """


        # 从所有FPN级别收集分数和框到此列表中。一旦收集完成，
        # 我们将执行NMS以过滤高度重叠的预测。
        pred_boxes_all_levels = []
        pred_classes_all_levels = []
        pred_scores_all_levels = []

        for level_name in locations_per_fpn_level.keys():

            # 从单个级别获取位置和预测。
            # 我们通过`[0]`索引预测以删除批次维度。
            level_locations = locations_per_fpn_level[level_name]
            level_cls_logits = pred_cls_logits[level_name][0]
            level_deltas = pred_boxreg_deltas[level_name][0]
            level_ctr_logits = pred_ctr_logits[level_name][0]

            ##################################################################
            # TODO: FCOS使用类别概率和中心度的几何平均值作为最终的置信度分数。
            # 这有助于去除远离对象中心的过多框。
            # 在此处计算此值（记住sigmoid(logits) = 概率）
            #
            # 然后按顺序执行以下步骤：
            #   1. 为每个框获取最自信预测的类别及其分数。
            #      使用level_pred_scores: (N, num_classes) => (N, )
            #   2. 只保留置信度分数高于参数中提供的阈值的预测。
            #   3. 使用预测的delta和位置获取预测框
            #   4. 裁剪超出输入图像高度和宽度的XYXY框坐标。
            ##################################################################
            # 可以删除这行：（但保持变量名不变）
            level_pred_boxes, level_pred_classes, level_pred_scores = (
                None,
                None,
                None,  # 需要张量形状：(N, 4) (N, ) (N, )
            )

            # 计算类别对数和中心度的几何平均值：
            level_pred_scores = torch.sqrt(
                level_cls_logits.sigmoid_() * level_ctr_logits.sigmoid_()
            )
            # 步骤 1:
            # 用你的代码替换"pass"语句
            level_pred_scores, level_pred_classes = level_pred_scores.max(dim=1)

            # 步骤 2:
            # 用你的代码替换"pass"语句
            stride = self.backbone.fpn_strides[level_name]

            level_pred_boxes = fcos_apply_deltas_to_locations(
                        level_deltas,
                        level_locations,
                        stride
                                )
            keep = level_pred_scores > test_score_thresh
            level_pred_boxes = level_pred_boxes[keep]
            level_pred_classes = level_pred_classes[keep]
            level_pred_scores = level_pred_scores[keep]
            # 步骤 3:
            # 用你的代码替换"pass"语句
            stride = self.backbone.fpn_strides[level_name]
           
            # 步骤 4: 使用`images`获取（高度，宽度）以进行裁剪。
            # 用你的代码替换"pass"语句
            H, W = images.shape[2], images.shape[3]
            level_pred_boxes[:, 0] = level_pred_boxes[:, 0].clamp(min=0, max=W)  # x1
            level_pred_boxes[:, 1] = level_pred_boxes[:, 1].clamp(min=0, max=H)  # y1
            level_pred_boxes[:, 2] = level_pred_boxes[:, 2].clamp(min=0, max=W)  # x2
            level_pred_boxes[:, 3] = level_pred_boxes[:, 3].clamp(min=0, max=H)  # y2
            ##################################################################
            #                          代码结束                                #
            ##################################################################

            pred_boxes_all_levels.append(level_pred_boxes)
            pred_classes_all_levels.append(level_pred_classes)
            pred_scores_all_levels.append(level_pred_scores)

        ######################################################################
        # 组合来自所有级别的预测并执行NMS。
        pred_boxes_all_levels = torch.cat(pred_boxes_all_levels)
        pred_classes_all_levels = torch.cat(pred_classes_all_levels)
        pred_scores_all_levels = torch.cat(pred_scores_all_levels)

        # 学生：此函数依赖于您的NMS实现。
        keep = class_spec_nms(
            pred_boxes_all_levels,
            pred_scores_all_levels,
            pred_classes_all_levels,
            iou_threshold=test_nms_thresh,
        )
        pred_boxes_all_levels = pred_boxes_all_levels[keep]
        pred_classes_all_levels = pred_classes_all_levels[keep]
        pred_scores_all_levels = pred_scores_all_levels[keep]
        return (
            pred_boxes_all_levels,
            pred_classes_all_levels,
            pred_scores_all_levels,
        )
