"""
该模块包含在单阶段和两阶段检测器实现中通用的类和函数。您需要在此处实现一些部分 -
浏览笔记本，您将找到关于何时实现此模块中内容的说明。
"""
from typing import Dict, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models
from torchvision.models import feature_extraction


def hello_common():
    print("Hello from common.py!")


class DetectorBackboneWithFPN(nn.Module):
    """
    检测主干网络：一个小型RegNet模型与特征金字塔网络(FPN)相结合。该模型接收批量输入图像，
    形状为 `(B, 3, H, W)`，并从三个不同的FPN级别提供特征，具有不同的形状和总步长：

        - 级别 p3: (out_channels, H /  8, W /  8)      步长 =  8
        - 级别 p4: (out_channels, H / 16, W / 16)      步长 = 16
        - 级别 p5: (out_channels, H / 32, W / 32)      步长 = 32

    注意：我们可以使用任何逐步下采样输入图像的卷积网络架构，并将其与FPN结合。
    我们使用足够小的主干网络，使其可以在Colab GPU上运行并获得足够好的性能。
    """

    def __init__(self, out_channels: int):
        super().__init__()
        self.out_channels = out_channels

        # 使用ImageNet预训练权重初始化。
        _cnn = models.regnet_x_400mf(pretrained=True)

        # Torchvision模型只返回最后一级的特征。检测器
        # 主干网络（带FPN）需要不同尺度的中间特征。
        # 因此，我们使用torchvision的特征提取器包装ConvNet。在这里，
        # 我们将获得名称为(c3, c4, c5)的输出特征，步长与
        # 上面描述的(p3, p4, p5)相同。
        self.backbone = feature_extraction.create_feature_extractor(
            _cnn,
            return_nodes={
                "trunk_output.block2": "c3",
                "trunk_output.block3": "c4",
                "trunk_output.block4": "c5",
            },
        )

        # 传递一批虚拟输入图像以推断(c3, c4, c5)的形状。
        # 特征是一个字典，键如上定义。值是
        # NCHW格式的张量批次，提供主干网络的中间特征。
        dummy_out = self.backbone(torch.randn(2, 3, 224, 224))
        dummy_out_shapes = [(key, value.shape) for key, value in dummy_out.items()]

      
    

        ######################################################################
        # TODO: 为FPN初始化额外的卷积层。                                   #
        #                                                                    #
        # 创建三个"横向"1x1卷积层来转换(c3, c4, c5)，                      #
        # 使它们都具有相同的`out_channels`。                                #
        # 然后创建三个"输出"3x3卷积层来转换合并的                          #
        # FPN特征以输出(p3, p4, p5)特征。                                 #
        # 所有卷积层的步长必须为1，并且填充方式要确保特征                  #
        # 不会因3x3卷积而被下采样。                                         #
        #                                                                    #
        # 提示：你必须使用上面定义的`dummy_out_shapes`来决定             #
        # 这些层的输入/输出通道。                                           #
        ######################################################################
        # 这行为像Python字典，但使PyTorch理解其中
        # 包含可训练的权重。
        # 添加三个横向1x1卷积和三个输出3x3卷积层。
        self.fpn_params = nn.ModuleDict()

        # Replace "pass" statement with your code
        self.fpn_params["lateral_c3"] = nn.Conv2d(dummy_out["c3"].shape[1], out_channels, kernel_size = 1)
        self.fpn_params["lateral_c4"] = nn.Conv2d(dummy_out['c4'].shape[1], out_channels, kernel_size = 1)
        self.fpn_params["lateral_c5"] = nn.Conv2d(dummy_out['c5'].shape[1], out_channels, kernel_size = 1)

        self.fpn_params["output_p3"] = nn.Conv2d(out_channels, out_channels, kernel_size = 3, stride=1, padding=1)
        self.fpn_params["output_p4"] = nn.Conv2d(out_channels, out_channels, kernel_size = 3, stride=1, padding=1)
        self.fpn_params["output_p5"] = nn.Conv2d(out_channels, out_channels, kernel_size = 3, stride=1, padding=1)

        ######################################################################
        #                            END OF YOUR CODE                        #
        ######################################################################

    @property
    def fpn_strides(self):
        """
        到FPN级别的总步长。对于固定的ConvNet，这些值
        与输入图像大小无关。您可以自由访问这些值
        来在FCOS / Faster R-CNN中实现您的逻辑。
        """
        return {"p3": 8, "p4": 16, "p5": 32}

    def forward(self, images: torch.Tensor):

        # 多尺度特征，字典键为：{"c3", "c4", "c5"}。
        backbone_feats = self.backbone(images)

        fpn_feats = {"p3": None, "p4": None, "p5": None}
        ######################################################################
        # TODO: 使用RegNet特征(c3, c4, c5)和上面创建的FPN卷积层填充输出FPN特征(p3, p4, p5) #
        # 提示：使用`F.interpolate`对FPN特征进行上采样。                #
        ######################################################################

        # Replace "pass" statement with your code
        lat5 = self.fpn_params['lateral_c5'](backbone_feats['c5'])
        fpn_feats['p5'] = self.fpn_params['output_p5'](lat5)
        upsampled_p5 = F.interpolate(lat5, size=backbone_feats['c4'].shape[-2:], mode="nearest")
        lat4 =self.fpn_params['lateral_c4'](backbone_feats['c4']) + upsampled_p5
        fpn_feats['p4'] = self.fpn_params['output_p4'](lat4)
        upsampled_p4 = F.interpolate(lat4, size=backbone_feats['c3'].shape[-2:], mode="nearest")
        lat3 = self.fpn_params['lateral_c3'](backbone_feats['c3']) + upsampled_p4
        fpn_feats['p3'] = self.fpn_params['output_p3'](lat3)
        ######################################################################
        #                            END OF YOUR CODE                        #
        ######################################################################

        return fpn_feats


def get_fpn_location_coords(
    shape_per_fpn_level: Dict[str, Tuple],
    strides_per_fpn_level: Dict[str, int],
    dtype: torch.dtype = torch.float32,
    device: str = None,
) -> Dict[str, torch.Tensor]:
    """
    将FPN特征图中的每个位置映射到图像上的一个点。这个点
    表示该位置感受野的中心。我们需要这样做是为了在所有FPN级别
    和GT框之间具有统一的坐标表示。

    参数：
        shape_per_fpn_level: FPN特征级别的形状，键为
            {"p3", "p4", "p5"}，值为特征形状 `(B, C, H, W)`。
        strides_per_fpn_level: 与上面相同键的字典，每个键对应一个
            整数值，表示相应FPN级别的步长。
            有关更多详细信息，请参见`backbone.py`。

    返回：
        Dict[str, torch.Tensor]
            与`shape_per_fpn_level`具有相同键的字典，值为
            形状为`(H * W, 2)`的张量，给出FPN位置在输入图像上的
            感受野中心的`(xc, yc)`坐标。
    """

    # 自动确定设备：如果没有指定，使用第一个特征图的设备
    if device is None:
        for level_name, feat_shape in shape_per_fpn_level.items():
            if isinstance(feat_shape, torch.Tensor):
                device = feat_shape.device
                break
        # 如果所有feat_shape都不是张量，则使用CPU
        if device is None:
            device = "cpu"
    # 将这些设置为`(N, 2)`张量，给出绝对位置坐标。
    location_coords = {
        level_name: None for level_name, _ in shape_per_fpn_level.items()
    }

    for level_name, feat_shape in shape_per_fpn_level.items():
        level_stride = strides_per_fpn_level[level_name]

        ######################################################################
        # TODO: 实现下面获取位置坐标的逻辑。                              #
        ######################################################################
        # Replace "pass" statement with your code
        # 处理feat_shape可能是张量的情况
        if isinstance(feat_shape, torch.Tensor):
            H, W = int(feat_shape.shape[2]), int(feat_shape.shape[3])
        else:
            H, W = feat_shape[2], feat_shape[3]
        y_coords = (torch.arange(H, dtype=dtype, device=device) + 0.5) * level_stride
        x_coords = (torch.arange(W, dtype=dtype, device=device) + 0.5) * level_stride
        Y, X = torch.meshgrid(y_coords, x_coords, indexing="ij")
        location_coords[level_name] = torch.stack([X, Y], dim=-1).reshape(-1, 2)
        ######################################################################
        #                             END OF YOUR CODE                       #
        ######################################################################
    return location_coords


def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float = 0.5):
    """
    非极大值抑制移除重叠的边界框。

    参数：
        boxes: 形状为(N, 4)的张量，给出要执行NMS的边界框的左上角和右下角坐标。
        scores: 形状为(N,)的张量，给出每个框的得分。
        iou_threshold: 丢弃所有IoU > iou_threshold的重叠框。

    返回：
        keep: torch.long张量，包含被NMS保留的元素的索引，按得分降序排序；
            形状为[num_kept_boxes]
    """

    if (not boxes.numel()) or (not scores.numel()):
        return torch.zeros(0, dtype=torch.long)

    keep = None
    #############################################################################
    # TODO: 实现非极大值抑制，迭代以下步骤：                                 #
    #       1. 在剩余的框中选择得分最高的框，                               #
    #          该框在之前的步骤中未被选择                                    #
    #       2. 消除IoU > 阈值的框                                             #
    #       3. 如果还有框剩余，转到步骤1                                     #
    #       你的实现不应该依赖于特定的设备类型；                            #
    #       必要时可以使用输入的设备。                                        #
    # 提示：你可以参考torchvision库代码：                                   #
    # github.com/pytorch/vision/blob/main/torchvision/csrc/ops/cpu/nms_kernel.cpp
    #############################################################################
    # Replace "pass" statement with your code
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort(descending=False)
    keep = []

    while order.numel() > 0:
        i = order[-1]
        keep.append(i.item())

        if order.numel() == 1:
            break

        xx1 = torch.max(x1[i], x1[order[:-1]])
        yy1 = torch.max(y1[i], y1[order[:-1]])
        xx2 = torch.min(x2[i], x2[order[:-1]])
        yy2 = torch.min(y2[i], y2[order[:-1]])

        w = torch.clamp(xx2 - xx1, min = 0)
        h = torch.clamp(yy2 - yy1, min = 0)
        inter = w * h

        union = areas[i] + areas[order[:-1]] - inter
        iou = inter / union

        mask = iou <= iou_threshold

        order = order[:-1][mask]

    keep = torch.tensor(keep, dtype=torch.long, device=boxes.device)
    #############################################################################
    #                              END OF YOUR CODE                             #
    #############################################################################
    return keep


def class_spec_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    class_ids: torch.Tensor,
    iou_threshold: float = 0.5,
):
    """
    包装`nms`使其成为特定于类的。将类ID作为`class_ids`传递。
    学生：这取决于你的`nms`实现。

    返回：
        keep: torch.long张量，包含被NMS保留的元素的索引，按得分降序排序；
            形状为[num_kept_boxes]
    """
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.int64, device=boxes.device)
    max_coordinate = boxes.max()
    offsets = class_ids.to(boxes) * (max_coordinate + torch.tensor(1).to(boxes))
    boxes_for_nms = boxes + offsets[:, None]
    keep = nms(boxes_for_nms, scores, iou_threshold)
    return keep
