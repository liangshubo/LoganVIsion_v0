import os
import time
import warnings

import torch
from PIL import Image, ImageDraw, ImageFont

from sympy.abc import alpha
from numpy import uint8
from sympy.testing.runtests import oldname
from torchmetrics.functional import accuracy

warnings.filterwarnings("ignore")
import re
import torch.nn as nn
import cv2
from ..utility import utility
#import utility.utility as utility
import torch.nn.utils as utils
from tqdm import tqdm
import numpy as np 
from ..evaluation_utils import *

from ..utility.make_optimizer import *
from ..base_trainer_1model_2loss import Trainer_1model_2loss
from torch.utils.tensorboard import SummaryWriter

# 适用于 用于多类别的语义分割  ,其中的多任务训练，这里是2个输出，两个损失函数 进行多任务 ，同时分类和分割 , 同时引入多帧  损失

class Trainer(Trainer_1model_2loss):
    def __init__(self,args,loader,model_list,loss_list,ckp):
        super(Trainer, self).__init__(args,loader,model_list,loss_list,ckp)
        self.summarywrite()
        # 用于评估时候的相关指标计算标注
        self.segment_class_names = {0:"背景",
            1: "S1肱骨大结节、肱骨小结节", 2: "S1肱二头肌长头腱短轴", 3: "三角肌", 4: "S2肱骨头表面",
            5: "S2肱二头肌长头腱长轴", 6: "S3肩胛下肌腱长轴", 7: "S3肱骨小结节表面",
            8: "S4肩胛下肌腱短轴", 9: "S4肱骨小结节表面", 10: "S5冈上肌腱长轴", 11: "S5肱骨大结节",
            12: "S5肩峰下囊", 13: "S6肱二头肌长头肌腱短轴", 14: "S6冈和冈下肌腱短轴",
            15: "S7冈下肌腱长轴", 16: "肱骨大结节", 17: "S8小圆肌长轴",
            18: "S10锁骨", 19: "S10肩峰", 20: "S10肩锁关节囊", 21: "S11肩峰",
            22: "S11喙突", 23: "S11喙肩韧带"
        }
        self.plane_class_name = ["S0:非标准切面","S1:肱二头肌长头腱短轴切面", "S2:肱二头肌长头腱长轴切面", "S3:肩胛下肌腱长轴切面", "S4:肩胛下肌腱短轴切面", "S5:冈上肌腱长轴切面", "S6:冈上肌腱短轴切面", "S7:冈下肌腱长轴切面", "S8:小圆肌长轴切面", "S10:肩锁关节切面", "S11:喙肩韧带切面"]
        self.segment_evaluator_index = utility.SegmentationMetric(args.num_class,class_names=self.segment_class_names)
        self.class_evaluator_index = utility.ClassificationEvaluator(11, class_names=self.plane_class_name)

        self.segment_postprocess = utility.ArgmaxPostProcessor()

        self.num_class = args.num_class
        self.lossmse = nn.MSELoss().cuda()
    # tensorboard init 
    def summarywrite(self):
        
        _,name = self.ckp.dir.split("/experiment/")
        #summary_save_path = r"/home/ubuntu4090/4T_disk/liangshubo/Sci_Plus/tensor"
        write_path = os.path.join(_,"tensorboard_log",name)
        if not os.path.exists(write_path):
            os.makedirs(write_path)
        self.writer = SummaryWriter(write_path)
    # tensorboard add
    def tensorboard_add_scalar(self,name,iqa,batch):
        epoch  = self.get_epoch()
        
        if isinstance(iqa, (torch.Tensor, np.ndarray)):
            iqa = iqa.item()
        self.writer.add_scalar(name,scalar_value = iqa,global_step = batch+len(self.loader_train)*epoch)          
        
    def cala_loss(self, output, mask,label_tensor,output_t_1,mask_t_1,label_tensor_t_1):  # output 输出 、 mask 是 分割的标签    、 label tensor 是 分类的标签
        loss1 = self.loss(output[0], label_tensor) + self.loss(output[1], label_tensor)  # 当前帧分类损失

        loss2 = self.loss2(output[2], mask) +  self.loss2(output[3], mask)    # 当前帧的分割损失
        loss_class_t_t_1 = self.lossmse(output[1],output_t_1[1])   # 当前帧和上一帧的分类一致性
        loss_segment_t_t_1 = self.lossmse(output[3],output_t_1[3])     # 当前帧和上一帧的分割一致性
        loss_t_t_1 = loss_class_t_t_1 + loss_segment_t_t_1
        loss = loss1 + loss2 +loss_t_t_1*0.01
        return loss,loss1,loss2,loss_t_t_1*0.01

    def output_process(self,output):

        return output

    def model_forward(self,image):
        output = self.model(image)
        return output

    def model_backward(self,batch,image,ground_truth,label_tensor,image_t_1,ground_truth_t_1,label_tensor_t_1):
        self.optimizer_zero_grad()
        output = self.model_forward(image)
        output = self.output_process(output) # output[0] ->class_plane  output[1] -> segment_output
        ### 计算上一帧的效果
        with torch.no_grad():
            output_t_1 = self.model_forward(image_t_1)

        loss,loss1,loss2 ,loss_t_t_1 = self.cala_loss(output, ground_truth,label_tensor,output_t_1,ground_truth_t_1,label_tensor_t_1)
        loss.backward()
        
        self.tensorboard_add_scalar("Loss1/train",loss1,batch)
        self.tensorboard_add_scalar("Loss2/Train", loss2, batch=batch)
        self.writer.flush()
        
        
        if self.args.gclip > 0:
                utils.clip_grad_value_(self.model.parameters(),self.args.gclip)
        self.optimizer_step()
        return loss_t_t_1

    def train(self):
        # 训练过程基本不需要更改
        self.loss_step()
        self.trainepoch_ckp_loss_logstart()
        self.model_train_control()
        timer_data, timer_model = utility.timer(), utility.timer()
        for batch, (image, ground_truth,label_tensor,image_t_1, ground_truth_t_1,label_tensor_t_1) in enumerate(self.loader_train):

            # - - - - - - - - - - - data_process - - - - - - - - - -
            image= self.prepare(image)
            ground_truth = self.prepare( ground_truth)
            label_tensor = self.prepare( label_tensor)

            image_t_1 = self.prepare(image_t_1)
            ground_truth_t_1 = self.prepare(ground_truth_t_1)
            label_tensor_t_1 = self.prepare(label_tensor_t_1)

            # - - - - - - - - - - - start time - - - - - - - - - - -
            timer_data.hold()
            timer_model.tic()

            # - - - - - - - - - - -model forward and loss_optimizer backward

            loss_t_t_1 = self.model_backward(batch,image,ground_truth,label_tensor,image_t_1,ground_truth_t_1,label_tensor_t_1)


            timer_model.hold()
            self.train_ckp_logwrite(batch,timer_model,timer_data,loss_t_t_1 )
            timer_data.tic()
        self.train_loss_logend()
        self.optimizer_schedule()

    def test(self):
        # 测试阶段只影响的是模型的前向传播过程 ， 以及随输出结果的处理过程，然后就是对评价指标的测量过程
        # 以及要更改对应日志文件输出
        torch.set_grad_enabled(False)
        self.testepoch_ckp_logstart()
        self.model_eval_control()
        timer_test = utility.timer()
        test_dataset_num, total_forward_time = 0, 0
        for idx_data, d in enumerate(self.loader_test):
            test_dataset_num += len(d.dataset)
            single_forward_time = 0
            # CLASS
            true_num = 0
            total_num = 0
            for image, ground_truth, label_tensor,nameext in tqdm(d, ncols=80):
                start = time.time()

                ## add ------------
                image = self.prepare(image)
                ground_truth = self.prepare(ground_truth)
                label_tensor = self.prepare(label_tensor)

                ## -------------------------------
                output = self.model_forward(image)
                output = self.output_process(output)
                torch.cuda.synchronize()
                end = time.time()
                single_forward_time += end - start
                # 这里output 的
                accuracy,true_num,total_num=self.output_quality_test(idx_data,output,ground_truth,label_tensor,true_num,total_num)

            total_forward_time += single_forward_time
            self.ckp.log[-1, idx_data] /= len(d)
            best = self.ckp.log.max(0)
            self.test_ckp_logwrite(d,idx_data,accuracy,best)
            
            # tensorboard 
            self.tensorboard_add_scalar("Miou/Test_{}".format(idx_data),self.ckp.log[-1, idx_data],self.get_epoch())
            self.writer.flush()

        self.ckp.write_log('\033[1;35m[ =======> Forward: {:.2f}s, FPS: {:.1f} <======= ] '.format(total_forward_time,test_dataset_num / total_forward_time))
        self.ckp.write_log('Saving...')
        self.test_epoch_save(best)
        self.test_ckp_logend(timer_test.toc())
        torch.set_grad_enabled(True)


    def eval(self):
        torch.set_grad_enabled(False)
        self.evlaepoch_ckp_logstart()
        self.model_eval_control()
        timer_test = utility.timer()
        test_dataset_num ,total_evaluation_time = 0,0
        prev_logits_ema = None
        old_name = None
        for idx_data, d in enumerate(self.loader_test):
            save_path = self.makdir_path(idx_data)
            test_dataset_num += len(d.dataset)
            evaluation_time = 0 # sin   gle dataset evaluation time
            for image, ground_true, label_tensor,nameext in tqdm(d, ncols=80):   # 在实际的推理过程中怎么处理呢 ？

                image = self.prepare(image)
                ground_truth = self.prepare(ground_true)
                label_tensor = self.prepare(label_tensor)

                # ------
                t_start = time.time()
                output = self.model_forward(image)
                output = self.output_process(output)
                if not self.args.cpu:
                    torch.cuda.synchronize()
                t_end = time.time()

                # case 分离的评估 ，也就是
                nowname = nameext[0].split(re.search(r'_(\d+)\.png$', nameext[0]).group(0))[0]
                if old_name is None or (nowname != old_name): # FIRST
                    self.segment_postprocess.smoother.reset()
                    prev_logits_ema = None

                if prev_logits_ema is None:
                    logits_smooth = output[3]
                else:
                    logits_smooth = self.segment_postprocess.temporal_smoothing_v2(prev_logits_ema,output[3],self.num_class)
                prev_logits_ema = output[3]

                #  这是进行优化

                old_name =nameext[0].split(re.search(r'_(\d+)\.png$', nameext[0]).group(0))[0]

                # 将叠加的分割结果 替换
                outputlist = [output[0],output[1],output[2],logits_smooth]


                evaluation_time += t_end - t_start
                # 对于分类这个要改一下，显示图像，标注预测类和实际类 ，而且不是用的 ,分割也要改
                input_array = tensor2array( image,self.args.rgb_range)  # 灰度的的numpy

                self.save_png_output(save_path,nameext[0],input_array,ground_true,label_tensor,outputlist)
                self.output_quality_eval(ground_true,label_tensor,outputlist)

            total_evaluation_time += evaluation_time
            segment_evluation_result = self.segment_evaluator_index.get_information()
            _, evluation_result = self.class_evaluator_index.evaluate(save_path)

            self.ckp.write_log(evluation_result)
            self.ckp.write_log(segment_evluation_result)

        self.ckp.write_log('\033[1;35m[ =======> Forward: {:.2f}s, FPS: {:.1f} <======= ] '.format(total_evaluation_time,test_dataset_num / total_evaluation_time))
        self.ckp.write_log('Saving...')
        self.test_ckp_logend(timer_test.toc())
        torch.set_grad_enabled(True)

    def prepare(self, image):
        device = torch.device('cpu' if self.args.cpu else 'cuda')

        def _prepare(tensor):
            return tensor.to(device)
        return _prepare( image)

    def save_png_output(self,save_path,name,image_array,ground_true,label_tensor,output):
        # ----------------------分割结果 ----------------
        def _mask_to_color(mask): # BGR
            VOC_COLORMAP = [
                [0, 0, 0], [0, 0, 255], [0,255 , 0], [128, 0, 0],   # 0-3
                [0, 0, 128], [128, 0, 128], [0, 128, 128], [128, 128, 128],   # 4-7
                [64, 0, 0], [192, 0, 0], [64, 128, 0], [192, 128, 0],         # 8-11
                [64, 0, 128], [192, 0, 128], [64, 128, 128], [192, 128, 128],  # 12 -15
                [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0], [0, 64, 128], # 16 -20
                [ 46,139 ,87],[210,180,140],[102,205,170],[233,150 ,22],[106 ,90,205 ], # 21 -25
                [165 ,42 ,42],[147 ,112, 219],[60 ,179, 113],[218 ,165 ,32 ],[188 ,143 ,143],  # 26 -30
                [255 ,105 ,180 ],[255,218,185],[  102 ,205 ,170 ]  # 31 -32
            ]
            color_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)  # MASK 的尺寸是  H，W   这里面是H，W，3 的构建一个
            for label in  np.unique(mask):
                if label < len(VOC_COLORMAP):
                # 对于每一个标签 的类 索引 ，如果对于输入的标签预测图，如果在预测索引是当前的标签的时候，将预测图的三通道设置为调色板的颜色
                    color_mask[mask == label] = VOC_COLORMAP[label]

            return color_mask

        #------------- 以上是局部函数自定义 -----------------------
        def _visualize_segmentation_fast(original_img,pred_mask, colored_label, alpha=0.5, background_class=0):
            """
            高效版本的语义分割可视化

            参数:
                original_img: 原始图像 (H,W,3) 或 (H,W)
                pred_mask : 预测标签 P模式
                colored_label: 彩色标签图 (H,W,3)
                alpha: 叠加透明度 (0-1)
                background_class: 背景类别索引 (默认为0)

            返回:
                overlay: 融合后的图像
            """
            # 确保原始图像是3通道
            if len(original_img.shape) == 2:
                original_img = cv2.cvtColor(original_img, cv2.COLOR_GRAY2BGR)

            # 创建背景掩码（背景类为True，非背景为False）
            # 通过检查每个像素是否为背景类来创建掩码
            background_mask = np.all(colored_label == [0, 0, 0], axis=-1)  # 用单通道会导致 显示亮度降低
            #background_mask = np.all(pred_mask==0)

            if  background_mask.all() == True:
                return  original_img


            # 出图像创建输
            overlay = original_img.copy()

            # 只对非背景区域应用透明度混合
            # 使用掩码索引只处理前景区域
            try:
                overlay[~background_mask] = cv2.addWeighted(
                    original_img[~background_mask],
                    1 - alpha,
                    colored_label[~background_mask],
                    alpha,
                    0
                )
            except TypeError:
                print(background_mask)
                print( original_img[~background_mask])
                print( colored_label[~background_mask])

            return overlay

        def _draw_legend(overlay_image, pred_mask, alpha, background_class=0):
            """
            在图像上绘制图例，支持透明颜色块和中文字符。

            参数:
                overlay_image (np.array): 已经叠加了分割掩码的图像。
                pred_mask (np.array): 预测的类别索引掩码。
                alpha (float): 用于图例颜色块的透明度，应与`_visualize_segmentation_fast`中的alpha一致。
                background_class (int): 不在图例中显示的背景类别索引。

            返回:
                np.array: 绘制了图例的最终图像。
            """

            VOC_COLORMAP = [
                [0, 0, 0], [0, 0, 255], [0, 255, 0], [128, 0, 0],  # 0-3
                [0, 0, 128], [128, 0, 128], [0, 128, 128], [128, 128, 128],  # 4-7
                [64, 0, 0], [192, 0, 0], [64, 128, 0], [192, 128, 0],  # 8-11
                [64, 0, 128], [192, 0, 128], [64, 128, 128], [192, 128, 128],  # 12 -15
                [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0], [0, 64, 128],  # 16 -20
                [46, 139, 87], [210, 180, 140], [102, 205, 170], [233, 150, 22], [106, 90, 205],  # 21 -25
                [165, 42, 42], [147, 112, 219], [60, 179, 113], [218, 165, 32], [188, 143, 143],  # 26 -30
                [255, 105, 180], [255, 218, 185], [102, 205, 170]  # 31 -32
            ]


            # 1. 筛选出需要显示的类别
            unique_labels = sorted([label for label in np.unique(pred_mask) if label != background_class])
            if not unique_labels:
                return overlay_image

            # 复制一份图像用于绘制
            overlay_with_boxes = overlay_image.copy()

            # 图例参数
            legend_start_x, legend_start_y = 10, 50
            box_height, box_width = 20, 30
            spacing, font_size = 7, 16

            # 用来存储文本信息，后续统一用Pillow绘制
            text_to_draw = []

            # --- 步骤一: 使用OpenCV绘制所有【透明】的颜色方块 ---
            for i, label in enumerate(unique_labels):
                y_pos = legend_start_y + i * (box_height + spacing)

                # 获取颜色(BGR格式)和类名
                color_bgr = VOC_COLORMAP[label] if label < len(VOC_COLORMAP) else [128, 128, 128]
                class_name = self.segment_class_names.get(label, f"类 {label}")

                # 定义方块区域
                box_start_x, box_start_y = legend_start_x, y_pos
                box_end_x, box_end_y = legend_start_x + box_width, y_pos + box_height

                # 防止图例超出图像边界
                if box_end_y > overlay_with_boxes.shape[0] or box_end_x > overlay_with_boxes.shape[1]:
                    continue

                # 核心：创建透明方块
                roi = overlay_with_boxes[box_start_y:box_end_y, box_start_x:box_end_x]  # 提取背景区域
                box_patch = np.full((box_height, box_width, 3), color_bgr, dtype=np.uint8)  # 创建纯色方块
                blended_roi = cv2.addWeighted(roi, 1 - alpha, box_patch, alpha, 0)  # 将方块与背景融合
                overlay_with_boxes[box_start_y:box_end_y, box_start_x:box_end_x] = blended_roi  # 放回原图

                # 记录文本位置和内容，供Pillow使用
                text_x = legend_start_x + box_width + 5
                text_y = y_pos + (box_height - font_size) // 2  # 垂直居中对齐
                text_to_draw.append({'text': class_name, 'pos': (text_x, text_y)})

            # --- 步骤二: 使用Pillow绘制所有【中文】文本 ---
            # 将OpenCV图像(BGR)转换为Pillow图像(RGB)
            pil_image = Image.fromarray(cv2.cvtColor(overlay_with_boxes, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_image)

            # 加载支持中文的字体
            # **重要提示**: 请将 "simhei.ttf" 替换为您系统上实际存在的中文字体文件路径。
            # Windows: "C:/Windows/Fonts/simhei.ttf" (黑体) 或 "msyh.ttc" (微软雅黑)
            # macOS/Linux: 您可能需要先安装字体，然后提供其路径。
            try:
                font_path = "/home/ubuntu4090/下载/HarmonyOS Sans /HarmonyOS_Sans_SC/HarmonyOS_SansSC_Medium.ttf"
                font = ImageFont.truetype(font_path, font_size)
            except IOError:
                print(f"警告: 中文字体 '{font_path}' 未找到。将使用默认字体，中文可能无法正常显示。")
                print("请提供一个有效的中文字体路径（例如 simhei.ttf）。")
                font = ImageFont.load_default()

            font_color_pil = (255, 255, 255)  # 白色

            # 统一绘制所有文本
            for item in text_to_draw:
                draw.text(item['pos'], item['text'], font=font, fill=font_color_pil)

            # --- 步骤三: 将Pillow图像转换回OpenCV图像(BGR) ---
            final_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

            return final_image
        # ---------------------------------------------------------
        # onehot  2 P mode label
        pred = torch.argmax(output[3].squeeze(), dim=0).cpu()
        # 后处理
        pred = self.segment_postprocess.process_batch(pred).numpy()
        # 类型转换
        image_array = np.array(image_array,dtype=uint8)
        # P模式 转换为 3通道的调色板图
        mask_color = _mask_to_color(pred)
        # 叠加到原图
        overlay = _visualize_segmentation_fast(image_array, pred,mask_color, alpha=0.3)
        # 添加 图例
        overlay = _draw_legend( overlay ,pred,alpha=0.5,background_class=0)

        # ----------------------分类结果 ----------------
        true_class = label_tensor.cpu().item()
        pred_class = np.argmax(np.array(output[1].cpu()))
        layer = nn.Softmax()
        confidence = layer(output[1])[:, pred_class]
        true_class_name = self.plane_class_name[true_class]
        pred_class_name = self.plane_class_name[pred_class]

        true_text = f"Label: {true_class_name}"
        pred_text = f"Pred: {pred_class_name} ({confidence.item():.2f})"
        # 绘制
        pil_image = Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_image)
        font_path = "/home/ubuntu4090/下载/HarmonyOS Sans /HarmonyOS_Sans_SC/HarmonyOS_SansSC_Medium.ttf"
        spacing, font_size = 7, 16
        font = ImageFont.truetype(font_path, font_size)
        font_color_pil = (255, 255, 255)  # 白色

        if true_class == pred_class:
            draw.text((10, 10),  true_text , font=font, fill=font_color_pil)
            draw.text((10, 29), pred_text, font=font, fill=font_color_pil)
        else:

            pred_text = f"Pred: {pred_class_name} ({confidence.item():.2f})" + " Prediction Incorrect (!)"
            draw.text((10, 10), true_text, font=font, fill=font_color_pil)
            draw.text((10, 29), pred_text, font=font, fill=  (255, 0, 0))

        final_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

        # ------------------------- save --------------
        png_save_path = os.path.join(save_path,"Png_Output")
        if not os.path.exists(png_save_path):
            os.makedirs(png_save_path)
        if name.find(".png")<0:
            cv2.imwrite(png_save_path +'/'+ name+'.png', final_image, [cv2.IMWRITE_PNG_COMPRESSION, 0])
        if name.find(".png")>0:
            cv2.imwrite(png_save_path +'/'+ name,final_image, [cv2.IMWRITE_PNG_COMPRESSION, 0])

    def output_quality_test(self,idx_data,output,ground_truth,label_tensor,true_num,total_num):
         # 测试数集指标 平均准确度、平均精确度 、平均召回率
         # 这里的miou 是不考虑背景的miou

        predictions = torch.argmax(output[3], dim=1)
        if len(predictions.shape) == 3:
            predictions = predictions.squeeze(0)
        if len(ground_truth.shape) == 3:
            ground_truth = ground_truth.squeeze(0)

        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
            if isinstance(ground_truth, torch.Tensor):
                ground_truth = ground_truth.cpu().numpy()
            self.segment_evaluator_index.addBatch(predictions, ground_truth)

            self.ckp.log[-1, idx_data] +=self.segment_evaluator_index.meanIntersectionOverUnion()

        accuray, true_num, total_num = utility.calc_accuray(output[1], label_tensor, true_num, total_num)
        return  accuray, true_num, total_num


    def output_quality_eval(self,ground_truth,label_tensor,output):
        # 这里只进行更新
        predictions = torch.argmax(output[3], dim=1)
        if len(predictions.shape) == 3:
            predictions = predictions.squeeze(0)
        if len(ground_truth.shape) == 3:
            ground_truth = ground_truth.squeeze(0)

        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        if isinstance(ground_truth, torch.Tensor):
            ground_truth = ground_truth.cpu().numpy()

        self.segment_evaluator_index.addBatch(predictions, ground_truth)
        self.class_evaluator_index.update(label_tensor, output[1])
        return

    def train_ckp_logwrite(self,batch,timer_model,timer_data,loss_t_t_1 ):
        '''
        类内隐保存当前损失数值
        Args:
            batch:
            timer_model:
            timer_data:
        Returns:
        '''
        if (batch + 1) % self.args.print_every == 0:
            self.ckp.write_log(
                    '[{}/{}]\t{} {} [Temp: {:.4f}]{:.1f}+{:.1f}s'.format(
                    (batch + 1) * self.args.batch_size,
                    len(self.loader_train.dataset),
                    self.loss.display_loss(batch),
                    self.loss2.display_loss(batch),loss_t_t_1.item(),
                    timer_model.release(),
                    timer_data.release()))


    def test_ckp_logwrite(self,d,idx_data,accuray,best):
        self.ckp.write_log(
            '[{}]\t SegmentMiou: {:.3f} PlaneAccuray {:.3f} (Best: {:.3f} @epoch {})'.format(
                d.dataset.test_dataset_name,
                self.ckp.log[-1, idx_data],
                accuray,
                best[0][idx_data],
                best[1][idx_data] + 1
            )
        )

    def evla_ckp_logwrite(self,d,idx_data,MSE,SSIM):
        best = self.ckp.log.max(0)
        self.ckp.write_log(
            '[{}]  PSNR: {:.4f} MSE-e3:{:.4f} SSIM:{:.4f}(BestPSNR: {:.4f} @epoch {})'.format(
                d.dataset.test_dataset_name,
                self.ckp.log[-1, idx_data], MSE * 1000, SSIM,
                best[0][idx_data],
                best[1][idx_data] + 1
            )
        )
