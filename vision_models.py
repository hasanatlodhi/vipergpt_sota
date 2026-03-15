"""
Adding a new functionality is easy. Just implement your new model as a subclass of BaseModel.
The code will make the rest: it will make it available for the processes to call by using
process(name, *args, **kwargs), where *args and **kwargs are the arguments of the models process() method.
"""

import abc
import backoff
import contextlib
import openai
from openai import OpenAI
import os
import re
import timeit
import torch
import torchvision
import warnings
from PIL import Image
from collections import Counter
from contextlib import redirect_stdout
from functools import partial
from itertools import chain
from joblib import Memory
from rich.console import Console
from torch import hub
from torch.nn import functional as F
from torchvision import transforms
from typing import List, Union

from configs import config
from utils import HiddenPrints

my_api_key=None
with open('api.key') as f:
    my_api_key = f.read().strip()

client = OpenAI(api_key=my_api_key)
cache = Memory('cache/' if config.use_cache else None, verbose=0)
device = "cuda" if torch.cuda.is_available() else "cpu"
console = Console(highlight=False)
HiddenPrints = partial(HiddenPrints, console=console, use_newline=config.multiprocessing)


# --------------------------- Base abstract model --------------------------- #

class BaseModel(abc.ABC):
    to_batch = False
    seconds_collect_data = 1.5  # Window of seconds to group inputs, if to_batch is True
    max_batch_size = 10  # Maximum batch size, if to_batch is True. Maximum allowed by OpenAI
    requires_gpu = True
    num_gpus = 1  # Number of required GPUs
    load_order = 0  # Order in which the model is loaded. Lower is first. By default, models are loaded alphabetically

    def __init__(self, gpu_number):
        self.dev = f'cuda:{gpu_number}' if device == 'cuda' else device

    @abc.abstractmethod
    def forward(self, *args, **kwargs):
        """
        If to_batch is True, every arg and kwarg will be a list of inputs, and the output should be a list of outputs.
        The way it is implemented in the background, if inputs with defaults are not specified, they will take the
        default value, but still be given as a list to the forward method.
        """
        pass

    @classmethod
    @abc.abstractmethod
    def name(cls) -> str:
        """The name of the model has to be given by the subclass"""
        pass

    @classmethod
    def list_processes(cls):
        """
        A single model can be run in multiple processes, for example if there are different tasks to be done with it.
        If multiple processes are used, override this method to return a list of strings.
        Remember the @classmethod decorator.
        If we specify a list of processes, the self.forward() method has to have a "process_name" parameter that gets
        automatically passed in.
        See GPT3Model for an example.
        """
        return [cls.name]


# ------------------------------ Specific models ---------------------------- #


class ObjectDetector(BaseModel):
    name = 'object_detector'

    def __init__(self, gpu_number=0):
        super().__init__(gpu_number)

        with HiddenPrints('ObjectDetector'):
            detection_model = hub.load('facebookresearch/detr', 'detr_resnet50', pretrained=True).to(self.dev)
            detection_model.eval()

        self.detection_model = detection_model

    @torch.no_grad()
    def forward(self, image: torch.Tensor):
        """get_object_detection_bboxes"""
        input_batch = image.to(self.dev).unsqueeze(0)  # create a mini-batch as expected by the model
        detections = self.detection_model(input_batch)
        p = detections['pred_boxes']
        p = torch.stack([p[..., 0], 1 - p[..., 3], p[..., 2], 1 - p[..., 1]], -1)  # [left, lower, right, upper]
        detections['pred_boxes'] = p
        return detections


class DepthEstimationModel(BaseModel):
    name = 'depth'

    def __init__(self, gpu_number=0, model_type='DPT_Large'):
        super().__init__(gpu_number)
        with HiddenPrints('DepthEstimation'):
            warnings.simplefilter("ignore")
            # Model options: MiDaS_small, DPT_Hybrid, DPT_Large
            depth_estimation_model = hub.load('intel-isl/MiDaS', model_type, pretrained=True).to(self.dev)
            depth_estimation_model.eval()

            midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")

        if model_type == "DPT_Large" or model_type == "DPT_Hybrid":
            self.transform = midas_transforms.dpt_transform
        else:
            self.transform = midas_transforms.small_transform

        self.depth_estimation_model = depth_estimation_model

    @torch.no_grad()
    def forward(self, image: torch.Tensor):
        """Estimate depth map"""
        image_numpy = image.cpu().permute(1, 2, 0).numpy() * 255
        input_batch = self.transform(image_numpy).to(self.dev)
        prediction = self.depth_estimation_model(input_batch)
        # Resize to original size
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=image_numpy.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()
        # We compute the inverse because the model returns inverse depth
        to_return = 1 / prediction
        to_return = to_return.cpu()
        return to_return  # To save: plt.imsave(path_save, prediction.cpu().numpy())


class CLIPModel(BaseModel):
    name = 'clip'

    def __init__(self, gpu_number=0, version="ViT-L/14@336px"):  # @336px
        super().__init__(gpu_number)

        import clip
        self.clip = clip

        with HiddenPrints('CLIP'):
            model, preprocess = clip.load(version, device=self.dev)
            model.eval()
            model.requires_grad_ = False
        self.model = model
        self.negative_text_features = None
        self.transform = self.get_clip_transforms_from_tensor(336 if "336" in version else 224)

    # @staticmethod
    def _convert_image_to_rgb(self, image):
        return image.convert("RGB")

    # @staticmethod
    def get_clip_transforms_from_tensor(self, n_px=336):
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(n_px, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(n_px),
            self._convert_image_to_rgb,
            transforms.ToTensor(),
            transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ])

    @torch.no_grad()
    def binary_score(self, image: torch.Tensor, prompt, negative_categories=None):
        is_video = isinstance(image, torch.Tensor) and image.ndim == 4
        if is_video:  # video
            image = torch.stack([self.transform(image[i]) for i in range(image.shape[0])], dim=0)
        else:
            image = self.transform(image).unsqueeze(0).to(self.dev)

        prompt_prefix = "photo of "
        prompt = prompt_prefix + prompt

        if negative_categories is None:
            if self.negative_text_features is None:
                self.negative_text_features = self.clip_negatives(prompt_prefix)
            negative_text_features = self.negative_text_features
        else:
            negative_text_features = self.clip_negatives(prompt_prefix, negative_categories)

        text = self.clip.tokenize([prompt]).to(self.dev)

        image_features = self.model.encode_image(image.to(self.dev))
        image_features = F.normalize(image_features, dim=-1)

        pos_text_features = self.model.encode_text(text)
        pos_text_features = F.normalize(pos_text_features, dim=-1)

        text_features = torch.concat([pos_text_features, negative_text_features], axis=0)

        # run competition where we do a binary classification
        # between the positive and all the negatives, then take the mean
        sim = (100.0 * image_features @ text_features.T).squeeze(dim=0)
        if is_video:
            query = sim[..., 0].unsqueeze(-1).broadcast_to(sim.shape[0], sim.shape[-1] - 1)
            others = sim[..., 1:]
            res = F.softmax(torch.stack([query, others], dim=-1), dim=-1)[..., 0].mean(-1)
        else:
            res = F.softmax(torch.cat((sim[0].broadcast_to(1, sim.shape[0] - 1),
                                       sim[1:].unsqueeze(0)), dim=0), dim=0)[0].mean()
        return res

    @torch.no_grad()
    def clip_negatives(self, prompt_prefix, negative_categories=None):
        if negative_categories is None:
            with open('useful_lists/random_negatives.txt') as f:
                negative_categories = [x.strip() for x in f.read().split()]
        # negative_categories = negative_categories[:1000]
        # negative_categories = ["a cat", "a lamp"]
        negative_categories = [prompt_prefix + x for x in negative_categories]
        negative_tokens = self.clip.tokenize(negative_categories).to(self.dev)

        negative_text_features = self.model.encode_text(negative_tokens)
        negative_text_features = F.normalize(negative_text_features, dim=-1)

        return negative_text_features

    @torch.no_grad()
    def classify(self, image: Union[torch.Tensor, list], categories: list[str], return_index=True):
        is_list = isinstance(image, list)
        if is_list:
            assert len(image) == len(categories)
            image = [self.transform(x).unsqueeze(0) for x in image]
            image_clip = torch.cat(image, dim=0).to(self.dev)
        elif len(image.shape) == 3:
            image_clip = self.transform(image).to(self.dev).unsqueeze(0)
        else:  # Video (process images separately)
            image_clip = torch.stack([self.transform(x) for x in image], dim=0).to(self.dev)

        # if len(image_clip.shape) == 3:
        #     image_clip = image_clip.unsqueeze(0)

        prompt_prefix = "photo of "
        categories = [prompt_prefix + x for x in categories]
        categories = self.clip.tokenize(categories).to(self.dev)

        text_features = self.model.encode_text(categories)
        text_features = F.normalize(text_features, dim=-1)

        image_features = self.model.encode_image(image_clip)
        image_features = F.normalize(image_features, dim=-1)

        if image_clip.shape[0] == 1:
            # get category from image
            softmax_arg = image_features @ text_features.T  # 1 x n
        else:
            if is_list:
                # get highest category-image match with n images and n corresponding categories
                softmax_arg = (image_features @ text_features.T).diag().unsqueeze(0)  # n x n -> 1 x n
            else:
                softmax_arg = (image_features @ text_features.T)

        similarity = (100.0 * softmax_arg).softmax(dim=-1).squeeze(0)
        if not return_index:
            return similarity
        else:
            result = torch.argmax(similarity, dim=-1)
            if result.shape == ():
                result = result.item()
            return result

    @torch.no_grad()
    def compare(self, images: list[torch.Tensor], prompt, return_scores=False):
        images = [self.transform(im).unsqueeze(0).to(self.dev) for im in images]
        images = torch.cat(images, dim=0)

        prompt_prefix = "photo of "
        prompt = prompt_prefix + prompt

        text = self.clip.tokenize([prompt]).to(self.dev)

        image_features = self.model.encode_image(images.to(self.dev))
        image_features = F.normalize(image_features, dim=-1)

        text_features = self.model.encode_text(text)
        text_features = F.normalize(text_features, dim=-1)

        sim = (image_features @ text_features.T).squeeze(dim=-1)  # Only one text, so squeeze

        if return_scores:
            return sim
        res = sim.argmax()
        return res

    def forward(self, image, prompt, task='score', return_index=True, negative_categories=None, return_scores=False):
        if task == 'classify':
            categories = prompt
            clip_sim = self.classify(image, categories, return_index=return_index)
            out = clip_sim
        elif task == 'score':
            clip_score = self.binary_score(image, prompt, negative_categories=negative_categories)
            out = clip_score
        else:  # task == 'compare'
            idx = self.compare(image, prompt, return_scores)
            out = idx
        if not isinstance(out, int):
            out = out.cpu()
        return out


class MaskRCNNModel(BaseModel):
    name = 'maskrcnn'

    def __init__(self, gpu_number=0, threshold=config.detect_thresholds.maskrcnn):
        super().__init__(gpu_number)
        with HiddenPrints('MaskRCNN'):
            obj_detect = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights='COCO_V1').to(self.dev)
            obj_detect.eval()
            obj_detect.requires_grad_(False)
        self.categories = torchvision.models.detection.MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1.meta['categories']
        self.obj_detect = obj_detect
        self.threshold = threshold

    def prepare_image(self, image):
        image = image.to(self.dev)
        return image

    @torch.no_grad()
    def detect(self, images: torch.Tensor, return_labels=True):
        if type(images) != list:
            images = [images]
        images = [self.prepare_image(im) for im in images]
        detections = self.obj_detect(images)
        for i in range(len(images)):
            height = detections[i]['masks'].shape[-2]
            # Just return boxes (no labels no masks, no scores) with scores > threshold
            if return_labels:  # In the current implementation, we only return labels
                d_i = detections[i]['labels'][detections[i]['scores'] > self.threshold]
                detections[i] = set([self.categories[d] for d in d_i])
            else:
                d_i = detections[i]['boxes'][detections[i]['scores'] > self.threshold]
                # Return [left, lower, right, upper] instead of [left, upper, right, lower]
                detections[i] = torch.stack([d_i[:, 0], height - d_i[:, 3], d_i[:, 2], height - d_i[:, 1]], dim=1)

        return detections

    def forward(self, image, return_labels=False):
        obj_detections = self.detect(image, return_labels)
        # Move to CPU before sharing. Alternatively we can try cloning tensors in CUDA, but may not work
        obj_detections = [(v.to('cpu') if isinstance(v, torch.Tensor) else list(v)) for v in obj_detections]
        return obj_detections


class OwlViTModel(BaseModel):
    name = 'owlvit'

    def __init__(self, gpu_number=0, threshold=config.detect_thresholds.owlvit):
        super().__init__(gpu_number)

        from transformers import OwlViTProcessor, OwlViTForObjectDetection

        with HiddenPrints("OwlViT"):
            processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
            model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32")
            model.eval()
            model.requires_grad_(False)
        self.model = model.to(self.dev)
        self.processor = processor
        self.threshold = threshold

    @torch.no_grad()
    def forward(self, image: torch.Tensor, text: List[str], return_labels: bool = False):
        if isinstance(image, list):
            raise TypeError("image has to be a torch tensor, not a list")
        if isinstance(text, str):
            text = [text]
        text_original = text
        text = ['a photo of a ' + t for t in text]
        inputs = self.processor(text=text, images=image, return_tensors="pt")  # padding="longest",
        inputs = {k: v.to(self.dev) for k, v in inputs.items()}
        outputs = self.model(**inputs)

        # Target image sizes (height, width) to rescale box predictions [batch_size, 2]
        target_sizes = torch.tensor([image.shape[1:]]).to(self.dev)
        # Convert outputs (bounding boxes and class logits) to COCO API
        results = self.processor.post_process(outputs=outputs, target_sizes=target_sizes)

        boxes, scores, labels = results[0]["boxes"], results[0]["scores"], results[0]["labels"]

        indices_good = scores > self.threshold
        boxes = boxes[indices_good]

        # Change to format where large "upper"/"lower" means more up
        left, upper, right, lower = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        height = image.shape[-2]
        boxes = torch.stack([left, height - lower, right, height - upper], -1)

        if return_labels:
            labels = labels[indices_good]
            labels = [text_original[lab].re('a photo of a ') for lab in labels]
            return boxes, labels

        return boxes.cpu()  # [x_min, y_min, x_max, y_max]


class GroundingDINOModel(BaseModel):
    name = 'grounding_dino'  # GroundingDINO model for object detection

    def __init__(self, gpu_number=0):
        super().__init__(gpu_number)
        
        from groundingdino.util.inference import load_model as load_dino_model
        
        with HiddenPrints("GroundingDINO"):
            model = load_dino_model(
                "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py",
                "groundingdino_swint_ogc.pth"
            )
            model.to(self.dev)
            model.eval()
        
        self.model = model
        self.box_threshold = 0.35
        self.text_threshold = 0.25
        
    
    def cap_image_size(self,image, max_side=800):
        _, h, w = image.shape
        max_dim = max(h, w)
        if max_dim <= max_side:
            return image

        scale = max_side / max_dim
        return F.interpolate(
            image.unsqueeze(0),
            scale_factor=scale,
            mode="bilinear",
            align_corners=False
        ).squeeze(0)

    @torch.no_grad()
    def forward(self, image: torch.Tensor, obj: Union[str, list], return_labels: bool = False,
                confidence_threshold=None):
        from groundingdino.util.inference import predict
        from PIL import Image as PILImage
        import numpy as np
        
        image=self.cap_image_size(image, max_side=800)
        # Prepare caption
        if isinstance(obj, list):
            caption = ' . '.join(obj) + ' .'
        else:
            caption = obj
        
        # Use provided confidence threshold or default
        box_threshold = confidence_threshold if confidence_threshold is not None else self.box_threshold
        
        # Run prediction
        boxes, logits, phrases = predict(
            model=self.model,
            image=image,
            caption=caption,
            box_threshold=box_threshold,
            text_threshold=self.text_threshold,
            device=self.dev
        )

        if boxes.shape[0] == 0:
            # No detections
            if return_labels:
                return torch.tensor([]).reshape(0, 4), []
            return torch.tensor([]).reshape(0, 4)
        
        # Convert boxes from normalized [cx, cy, w, h] to [left, lower, right, upper]
        # GroundingDINO returns boxes in format: [center_x, center_y, width, height] normalized to [0, 1]
        height, width = image.shape[-2], image.shape[-1]
        
        cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        
        # Convert to pixel coordinates
        cx = cx * width
        cy = cy * height
        w = w * width
        h = h * height
        
        # Convert to [left, lower, right, upper] format
        # Note: GroundingDINO uses standard image coordinates (origin at top-left)
        # So we need to convert: lower = height - top, upper = height - bottom
        left = cx - w / 2
        right = cx + w / 2
        top = cy - h / 2
        bottom = cy + h / 2
        
        # Convert to [left, lower, right, upper] where lower/upper are measured from bottom
        boxes_out = torch.stack([left, height - bottom, right, height - top], dim=1)
        
        if return_labels:
            if isinstance(obj, list):
                # Map phrases back to original labels
                labels = []
                for phrase in phrases:
                    phrase_clean = phrase.lower().strip()
                    # Find best match in obj list
                    best_idx = 0
                    for idx, o in enumerate(obj):
                        if o.lower() in phrase_clean or phrase_clean in o.lower():
                            best_idx = idx
                            break
                    labels.append(best_idx)
                return boxes_out, labels
            else:
                return boxes_out, list(range(len(boxes_out)))
        
        return boxes_out


# GLIP model is disabled - using GroundingDINO instead (see above)


# TCL model is disabled (entire class removed for brevity)


@cache.cache(ignore=['result'])
def gpt3_cache_aux(fn_name, prompts, temperature, n_votes, result):
    """
    This is a trick to manually cache results from GPT-3. We want to do it manually because the queries to GPT-3 are
    batched, and caching doesn't make sense for batches. With this we can separate individual samples in the batch
    """
    return result


class GPT3Model(BaseModel):
    name = 'gpt3'
    to_batch = False
    requires_gpu = False

    def __init__(self, gpu_number=0):
        super().__init__(gpu_number=gpu_number)
        with open(config.gpt3.qa_prompt) as f:
            self.qa_prompt = f.read().strip()
        with open(config.gpt3.guess_prompt) as f:
            self.guess_prompt = f.read().strip()
        self.temperature = config.gpt3.temperature
        self.n_votes = config.gpt3.n_votes
        self.model = config.gpt3.model

    # initial cleaning for reference QA results
    @staticmethod
    def process_answer(answer):
        answer = answer.lstrip()  # remove leading spaces (our addition)
        answer = answer.replace('.', '').replace(',', '').lower()
        to_be_removed = {'a', 'an', 'the', 'to', ''}
        answer_list = answer.split(' ')
        answer_list = [item for item in answer_list if item not in to_be_removed]
        return ' '.join(answer_list)

    @staticmethod
    def get_union(lists):
        return list(set(chain.from_iterable(lists)))

    @staticmethod
    def most_frequent(answers):
        answer_counts = Counter(answers)
        return answer_counts.most_common(1)[0][0]

    def process_guesses(self, prompts):
        prompt_base = self.guess_prompt
        prompts_total = []
        for p in prompts:
            question, guess1, _ = p
            if len(guess1) == 1:
                # In case only one option is given as a guess
                guess1 = [guess1[0], guess1[0]]
            prompts_total.append(prompt_base.format(question, guess1[0], guess1[1]))
        response = self.process_guesses_fn(prompts_total)
        if self.n_votes > 1:
            response_ = []
            for i in range(len(prompts)):
                if self.model == 'chatgpt':
                    resp_i = [r['message']['content'] for r in
                              response['choices'][i * self.n_votes:(i + 1) * self.n_votes]]
                else:
                    resp_i = [r['text'] for r in response['choices'][i * self.n_votes:(i + 1) * self.n_votes]]
                response_.append(self.most_frequent(resp_i).lstrip())
            response = response_
        else:
            if self.model == 'chatgpt':
                response = [r['message']['content'].lstrip() for r in response['choices']]
            else:
                response = [r['text'].lstrip() for r in response['choices']]
        return response

    def process_guesses_fn(self, prompt):
        # The code is the same as get_qa_fn, but we separate in case we want to modify it later
        response = self.query_gpt3(prompt, model=self.model, max_tokens=5, logprobs=True, stream=False,
                                   stop=["\n", "<|endoftext|>"])
        return response

    def get_qa(self, prompts, prompt_base: str = None) -> list[str]:
        if prompt_base is None:
            prompt_base = self.qa_prompt

        prompts_total = [prompt_base.format(p) for p in prompts]
        response = self.get_qa_fn(prompts_total)

        if self.n_votes > 1:
            response_ = []
            for i in range(len(prompts)):
                if self.model == 'chatgpt':
                    resp_i = [
                        r.message.content
                        for r in response.choices[i * self.n_votes:(i + 1) * self.n_votes]
                    ]
                else:
                    resp_i = [
                        r.text
                        for r in response.choices[i * self.n_votes:(i + 1) * self.n_votes]
                    ]
                response_.append(self.most_frequent(resp_i))
            return response_

        else:
            if self.model == 'chatgpt':
                return [r.message.content for r in response.choices]
            else:
                return [self.process_answer(r.message.content) for r in response.choices]

    def get_qa_fn(self, prompt):
        response = self.query_gpt3(prompt, model=self.model, max_tokens=5, logprobs=True, stream=False,
                                   stop=["\n", "<|endoftext|>"])
        return response

    def get_general(self, prompts) -> list[str]:
        response = self.query_gpt3(
            prompts,
            model=self.model,
            max_tokens=512,
            top_p=1,
            frequency_penalty=0,
            presence_penalty=0
        )

        if self.model == 'chatgpt':
            return [r.message.content for r in response.choices]
        else:
            return [r.message.content for r in response.choices]

    def query_gpt3(self, prompt, model="text-davinci-003", max_tokens=16, logprobs=None, stream=False,
                   stop=None, top_p=1, frequency_penalty=0, presence_penalty=0):
        
        if model == "chatgpt":
            messages = [{"role": "user", "content": p} for p in prompt]
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                max_tokens=max_tokens,
                temperature=self.temperature,
                timeout=30,
            )
        else:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages = [{"role": "user", "content": p} for p in prompt],
                max_tokens=max_tokens,
                logprobs=logprobs,
                temperature=self.temperature,
                stream=stream,
                stop=stop,
                top_p=top_p,
                frequency_penalty=frequency_penalty,
                presence_penalty=presence_penalty,
                n=self.n_votes,
                timeout=30,
            )
        return response

    def forward(self, prompt, process_name):
        if not self.to_batch:
            prompt = [prompt]

        if process_name == 'gpt3_qa':
            # if items in prompt are tuples, then we assume it is a question and context
            if isinstance(prompt[0], tuple) or isinstance(prompt[0], list):
                prompt = [question.format(context) for question, context in prompt]

        to_compute = None
        results = []
        # Check if in cache
        if config.use_cache:
            for p in prompt:
                # This is not ideal, because if not found, later it will have to re-hash the arguments.
                # But I could not find a better way to do it.
                result = gpt3_cache_aux(process_name, p, self.temperature, self.n_votes, None)
                results.append(result)  # If in cache, will be actual result, otherwise None
            to_compute = [i for i, r in enumerate(results) if r is None]
            prompt = [prompt[i] for i in to_compute]

        if len(prompt) > 0:
            if process_name == 'gpt3_qa':
                response = self.get_qa(prompt)
            elif process_name == 'gpt3_guess':
                response = self.process_guesses(prompt)
            else:  # 'gpt3_general', general prompt, has to be given all of it
                
                response = self.get_general(prompt)
        else:
            response = []  # All previously cached

        if config.use_cache:
            for p, r in zip(prompt, response):
                # "call" forces the overwrite of the cache
                gpt3_cache_aux.call(process_name, p, self.temperature, self.n_votes, r)
            for i, idx in enumerate(to_compute):
                results[idx] = response[i]
        else:
            results = response

        if not self.to_batch:
            results = results[0]
        return results

    @classmethod
    def list_processes(cls):
        return ['gpt3_' + n for n in ['qa', 'guess', 'general']]


# @cache.cache
@backoff.on_exception(backoff.expo, Exception, max_tries=10)
def codex_helper(extended_prompt):
    assert 0 <= config.codex.temperature <= 1
    assert 1 <= config.codex.best_of <= 20

    if config.codex.model in ("gpt-4", "gpt-4o-mini"):
        if not isinstance(extended_prompt, list):
            extended_prompt = [extended_prompt]
        responses = [client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Only answer with a function starting def execute_command."},
                {"role": "user", "content": prompt}
            ],
            temperature=config.codex.temperature,
            max_tokens=config.codex.max_tokens,
            top_p=1.,
            frequency_penalty=0,
            presence_penalty=0,
            stop=["\n\n"],
        )
            for prompt in extended_prompt]
        
        # Extract function body from each response
        resp = []
        for r in responses:
            content = r.choices[0].message.content
            
            # Remove markdown code fences if present
            content = content.replace('```python', '').replace('```', '')
            
            # Extract only the function body (remove the function definition line)
            lines = content.split('\n')
            body_lines = []
            found_def = False
            
            for line in lines:
                if line.strip().startswith('def execute_command'):
                    found_def = True
                    continue
                if found_def and line.strip():  # Skip empty lines at start
                    body_lines.append(line)
            
            # Join the body lines
            body = '\n'.join(body_lines)
            resp.append(body)
            
    else:
        warnings.warn('OpenAI Codex is deprecated. Please use GPT-4 or GPT-3.5-turbo.')
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=config.codex.temperature,
            prompt=extended_prompt,
            max_tokens=config.codex.max_tokens,
            top_p=1,
            frequency_penalty=0,
            presence_penalty=0,
            best_of=config.codex.best_of,
            stop=["\n\n"],
        )

        if isinstance(extended_prompt, list):
            resp = [r['text'] for r in response['choices']]
        else:
            resp = response['choices'][0]['text']

    return resp
    assert 0 <= config.codex.temperature <= 1
    assert 1 <= config.codex.best_of <= 20

    if config.codex.model in ("gpt-4", "gpt-4o-mini"):
        if not isinstance(extended_prompt, list):
            extended_prompt = [extended_prompt]
        responses = [client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Only answer with a function starting def execute_command."},
                {"role": "user", "content": prompt}
            ],
            temperature=config.codex.temperature,
            max_tokens=config.codex.max_tokens,
            top_p=1.,
            frequency_penalty=0,
            presence_penalty=0,
            stop=["\n\n"],
        )
            for prompt in extended_prompt]
        
        # Extract function body from each response
        resp = []
        for r in responses:
            content = r.choices[0].message.content
            
            # Extract only the function body (remove the function definition line)
            lines = content.split('\n')
            body_lines = []
            found_def = False
            
            for line in lines:
                if line.strip().startswith('def execute_command'):
                    found_def = True
                    continue
                if found_def:
                    body_lines.append(line)
            
            # Join the body lines
            body = '\n'.join(body_lines)
            resp.append(body)
            
    else:
        warnings.warn('OpenAI Codex is deprecated. Please use GPT-4 or GPT-3.5-turbo.')
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=config.codex.temperature,
            prompt=extended_prompt,
            max_tokens=config.codex.max_tokens,
            top_p=1,
            frequency_penalty=0,
            presence_penalty=0,
            best_of=config.codex.best_of,
            stop=["\n\n"],
        )

        if isinstance(extended_prompt, list):
            resp = [r['text'] for r in response['choices']]
        else:
            resp = response['choices'][0]['text']

    return resp
    assert 0 <= config.codex.temperature <= 1
    assert 1 <= config.codex.best_of <= 20

    if config.codex.model in ("gpt-4", "gpt-4o-mini"):
        if not isinstance(extended_prompt, list):
            extended_prompt = [extended_prompt]
        responses = [client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                # {"role": "system", "content": "You are a helpful assistant."},
                {"role": "system", "content": "Only answer with a function starting def execute_command."},
                {"role": "user", "content": prompt}
            ],
            temperature=config.codex.temperature,
            max_tokens=config.codex.max_tokens,
            top_p=1.,
            frequency_penalty=0,
            presence_penalty=0,
            #                 best_of=config.codex.best_of,
            stop=["\n\n"],
        )
            for prompt in extended_prompt]
        resp = [r.choices[0].message.content.replace("execute_command(image)",
                                                              "execute_command(image, my_fig, time_wait_between_lines, syntax)")
                for r in responses]
    #         if len(resp) == 1:
    #             resp = resp[0]
    else:
        warnings.warn('OpenAI Codex is deprecated. Please use GPT-4 or GPT-3.5-turbo.')
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=config.codex.temperature,
            prompt=extended_prompt,
            max_tokens=config.codex.max_tokens,
            top_p=1,
            frequency_penalty=0,
            presence_penalty=0,
            best_of=config.codex.best_of,
            stop=["\n\n"],
        )

        if isinstance(extended_prompt, list):
            resp = [r['text'] for r in response['choices']]
        else:
            resp = response['choices'][0]['text']

    return resp


class CodexModel(BaseModel):
    name = 'codex'
    requires_gpu = False
    max_batch_size = 5

    # Not batched, but every call will probably be a batch (coming from the same process)

    def __init__(self, gpu_number=0):
        super().__init__(gpu_number=gpu_number)
        with open(config.codex.prompt) as f:
            self.base_prompt = f.read().strip()
        self.fixed_code = None
        if config.use_fixed_code:
            with open(config.fixed_code_file) as f:
                self.fixed_code = f.read()

    def forward(self, prompt, input_type='image', prompt_file=None, base_prompt=None, extra_context=None):
        if config.use_fixed_code:  # Use the same program for every sample, like in socratic models
            return [self.fixed_code] * len(prompt) if isinstance(prompt, list) else self.fixed_code

        if prompt_file is not None and base_prompt is None:  # base_prompt takes priority
            with open(prompt_file) as f:
                base_prompt = f.read().strip()
        elif base_prompt is None:
            base_prompt = self.base_prompt

        if isinstance(prompt, list):
            extended_prompt = [base_prompt.replace("INSERT_QUERY_HERE", p).
                               replace('INSERT_TYPE_HERE', input_type).
                               replace('EXTRA_CONTEXT_HERE', str(ec))
                               for p, ec in zip(prompt, extra_context)]
        elif isinstance(prompt, str):
            extended_prompt = [base_prompt.replace("INSERT_QUERY_HERE", prompt).
                               replace('INSERT_TYPE_HERE', input_type).
                               replace('EXTRA_CONTEXT_HERE', extra_context)]
        else:
            raise TypeError("prompt must be a string or a list of strings")

        result = self.forward_(extended_prompt)
        if not isinstance(prompt, list):
            result = result[0] if result else None

        return result

    def forward_(self, extended_prompt):
        if len(extended_prompt) > self.max_batch_size:
            response = []
            for i in range(0, len(extended_prompt), self.max_batch_size):
                response += self.forward_(extended_prompt[i:i + self.max_batch_size])
            return response
        try:
            response = codex_helper(extended_prompt)
        except Exception as e:
            # Handle both old and new OpenAI error formats
            error_type = type(e).__name__
            if 'RateLimitError' in error_type or 'rate_limit' in str(e).lower():
                print("Retrying Codex, splitting batch")
                if len(extended_prompt) == 1:
                    warnings.warn("This is taking too long, maybe OpenAI is down? (status.openai.com/)")
                # Will only be here after the number of retries in the backoff decorator.
                # It probably means a single batch takes up the entire rate limit.
                sub_batch_1 = extended_prompt[:len(extended_prompt) // 2]
                sub_batch_2 = extended_prompt[len(extended_prompt) // 2:]
                if len(sub_batch_1) > 0:
                    response_1 = self.forward_(sub_batch_1)
                else:
                    response_1 = []
                if len(sub_batch_2) > 0:
                    response_2 = self.forward_(sub_batch_2)
                else:
                    response_2 = []
                response = response_1 + response_2
            else:
                # Some other error like an internal OpenAI error
                print(f"Error in codex model: {e}")
                print("Retrying Codex")
                try:
                    response = self.forward_(extended_prompt)
                except Exception as retry_error:
                    print(f"Retry also failed: {retry_error}")
                    # Return empty/error responses instead of None
                    response = ["# Error: Could not generate code"] * len(extended_prompt)
        return response


class CodeLlama(CodexModel):
    name = 'codellama'
    requires_gpu = True
    max_batch_size = 3
    load_order = 1  # Load this model last

    # Not batched, but every call will probably be a batch (coming from the same process)

    def __init__(self, gpu_number=0):
        super().__init__(gpu_number=gpu_number)

        from transformers import LlamaForCausalLM, CodeLlamaTokenizer

        # Load Llama2
        model_id = config.codex.codellama_model_name

        if model_id.startswith('/'):
            assert os.path.exists(model_id), \
                f'Model path {model_id} does not exist. If you use the model ID it will be downloaded automatically'
        else:
            assert model_id in ['codellama/CodeLlama-7b-hf', 'codellama/CodeLlama-13b-hf', 'codellama/CodeLlama-34b-hf',
                                'codellama/CodeLlama-7b-Python-hf', 'codellama/CodeLlama-13b-Python-hf',
                                'codellama/CodeLlama-34b-Python-hf', 'codellama/CodeLlama-7b-Instruct-hf',
                                'codellama/CodeLlama-13b-Instruct-hf', 'codellama/CodeLlama-34b-Instruct-hf']
        self.tokenizer = CodeLlamaTokenizer.from_pretrained(model_id)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = 'left'

        # Compute this when the other models have already been loaded
        # Ignore gpu number
        usage_ratio = 0.15  # If it is small, it will use more GPUs, which will allow larger batch sizes
        leave_empty = 0.7  # If other models are using more than (1-leave_empty) of memory, do not use
        max_memory = {}
        for gpu_number in range(torch.cuda.device_count()):
            mem_available = torch.cuda.mem_get_info(f'cuda:{gpu_number}')[0]
            if mem_available <= leave_empty * torch.cuda.get_device_properties(gpu_number).total_memory:
                mem_available = 0
            max_memory[gpu_number] = mem_available * usage_ratio
            if gpu_number == 0:
                max_memory[gpu_number] /= 10
        self.model = LlamaForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            # load_in_8bit=True,  # For some reason this results in OOM when doing forward pass
            device_map="sequential",
            max_memory=max_memory,
        )
        self.model.eval()

    def run_codellama(self, prompt):
        input_ids = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)["input_ids"]
        generated_ids = self.model.generate(input_ids.to("cuda"), max_new_tokens=128)
        generated_ids = generated_ids[:, input_ids.shape[-1]:]
        generated_text = [self.tokenizer.decode(gen_id, skip_special_tokens=True) for gen_id in generated_ids]
        generated_text = [text.split('\n\n')[0] for text in generated_text]
        return generated_text

    def forward_(self, extended_prompt):
        if len(extended_prompt) > self.max_batch_size:
            response = []
            for i in range(0, len(extended_prompt), self.max_batch_size):
                response += self.forward_(extended_prompt[i:i + self.max_batch_size])
            return response
        with torch.no_grad():
            response = self.run_codellama(extended_prompt)
        # Clear GPU memory
        torch.cuda.empty_cache()
        return response


class SmolVLMModel(BaseModel):
    name = 'smolvlm'
    to_batch = True
    max_batch_size = 32
    seconds_collect_data = 0.2  # The queue has additionally the time it is executing the previous forward pass

    def __init__(self, gpu_number=0, half_precision=True):
        super().__init__(gpu_number)

        from transformers import AutoModelForVision2Seq, SmolVLMProcessor
        from PIL import Image as PILImage

        model_id = "HuggingFaceTB/SmolVLM-Instruct"

        with warnings.catch_warnings(), HiddenPrints("SmolVLM"), torch.cuda.device(self.dev):
            # Load processor + model
            self.processor = SmolVLMProcessor.from_pretrained(model_id)
            self.model = AutoModelForVision2Seq.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if half_precision else torch.float32,
            ).to(self.dev)
            self.model.eval()

        self.half_precision = half_precision
        self.max_words = 50
        self.max_new_tokens = 128

    def tensor_to_pil(self,img: torch.Tensor):
        
        from torchvision.transforms.functional import to_pil_image

        # If batch dimension exists, remove it
        if img.ndim == 4:
            img = img[0]

        # Ensure channel-first
        assert img.ndim == 3 and img.shape[0] in [1, 3], "Expected C×H×W tensor"

        # If normalized, unnormalize FIRST (adjust values if needed)
        # Uncomment if applicable:
        # img = unnormalize(
        #     img,
        #     mean=[0.485, 0.456, 0.406],
        #     std=[0.229, 0.224, 0.225],
        # )

        # Clamp to valid range
        img = img.clamp(0, 1)

        return to_pil_image(img)
        
    @torch.no_grad()
    def caption(self, image, prompt=None):
        """Generate captions for images"""
        if not isinstance(image, list):
            image = [image]
        
        # Convert tensors to PIL images if needed
        pil_images = []
        for img in image:
            if isinstance(img, torch.Tensor):
                pil_images.append(self.tensor_to_pil(img))
            else:
                pil_images.append(img)
        
        results = []
        for pil_img in pil_images:
            # Build message for caption
            caption_text = prompt if prompt else "Describe this image."
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": caption_text}
                    ],
                }
            ]
            
            # Apply chat template + prepare inputs
            prompt_text = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
            )
            
            # Tokenize and add image tensors
            inputs = self.processor(
                text=prompt_text,
                images=[pil_img],
                return_tensors="pt"
            )
            
            # Move tensors to model device
            inputs = {k: v.to(self.dev) for k, v in inputs.items()}
            
            
            # Generate output text
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
            )
            
            # Decode the generated text
            generated_text = self.processor.batch_decode(
                output_ids,
                skip_special_tokens=True
            )[0]
            
            results.append(generated_text.strip())
        print("huhhuhuhuh  smol: ",results)
        return results

    def pre_question(self, question):
        # from LAVIS blip_processors - keep for compatibility
        question = re.sub(
            r"([.!\"()*#:;~])",
            "",
            question.lower(),
        )
        question = question.rstrip(" ")

        # truncate question
        question_words = question.split(" ")
        if len(question_words) > self.max_words:
            question = " ".join(question_words[: self.max_words])

        return question

    @torch.no_grad()
    def qa(self, image, questions):
        """Answer questions about images"""
        if not isinstance(image, list):
            image = [image]
        if not isinstance(questions, list):
            questions = [questions]
        

        # Convert tensors to PIL images if needed
        from PIL import Image as PILImage
        pil_images = []
        for img in image:
            if isinstance(img, torch.Tensor):
                pil_images.append(self.tensor_to_pil(img))
            else:
                pil_images.append(img)
        
        results = []
        for pil_img, question in zip(pil_images, questions):
            # Build message for QA
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": question}
                    ],
                }
            ]
            
            # Apply chat template + prepare inputs
            prompt_text = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
            )
            
            # Tokenize and add image tensors
            inputs = self.processor(
                text=prompt_text,
                images=[pil_img],
                return_tensors="pt"
            )
            
            # Move tensors to model device
            inputs = {k: v.to(self.dev) for k, v in inputs.items()}
            
            # Generate output text
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
            )
            
            # Decode the generated text
            generated_text = self.processor.batch_decode(
                output_ids,
                skip_special_tokens=True
            )[0]
            
            results.append(generated_text.strip())
        return results

    def forward(self, image, question=None, task='caption'):
        if not self.to_batch:
            image, question, task = [image], [question], [task]

        # Note: Do NOT multiply by 255 here - tensor_to_pil expects [0,1] float tensors
        # and to_pil_image() handles the conversion properly

        # Separate into qa and caption batches.
        questions_qa = [q for q, t in zip(question, task) if t == 'qa']
        images_qa = [im for i, im in enumerate(image) if task[i] == 'qa']
        images_caption = [im for i, im in enumerate(image) if task[i] == 'caption']

        with torch.cuda.device(self.dev):
            response_qa = self.qa(images_qa, questions_qa) if len(images_qa) > 0 else []
            response_caption = self.caption(images_caption) if len(images_caption) > 0 else []

        response = []
        for t in task:
            if t == 'qa':
                response.append(response_qa.pop(0))
            else:
                response.append(response_caption.pop(0))

        if not self.to_batch:
            response = response[0]
        return response


class UniChartModel(BaseModel):
    name = 'unichart'

    def __init__(self, gpu_number=0, model_name='ahmed-masry/unichart-chartqa-960'):
        super().__init__(gpu_number)

        from transformers import DonutProcessor, VisionEncoderDecoderModel

        self.model_name = model_name
        dev_ctx = torch.cuda.device(self.dev) if str(self.dev).startswith('cuda') else contextlib.nullcontext()
        with warnings.catch_warnings(), HiddenPrints('UniChart'), dev_ctx:
            self.model = VisionEncoderDecoderModel.from_pretrained(model_name).to(self.dev)
            self.processor = DonutProcessor.from_pretrained(model_name)
            self.model.eval()

    def tensor_to_pil(self, img: torch.Tensor):
        from torchvision.transforms.functional import to_pil_image

        if img.ndim == 4:
            img = img[0]

        assert img.ndim == 3 and img.shape[0] in [1, 3], 'Expected CxHxW tensor'
        img = img.clamp(0, 1)
        return to_pil_image(img)

    @torch.no_grad()
    def qa(self, image, questions):
        if not isinstance(image, list):
            image = [image]
        if not isinstance(questions, list):
            questions = [questions]

        if len(questions) == 1 and len(image) > 1:
            questions = questions * len(image)

        results = []
        for img, question in zip(image, questions):
            if isinstance(img, torch.Tensor):
                pil_img = self.tensor_to_pil(img)
            else:
                pil_img = img.convert('RGB')

            prompt = f'<chartqa> {question} <s_answer>'
            decoder_input_ids = self.processor.tokenizer(
                prompt,
                add_special_tokens=False,
                return_tensors='pt',
            ).input_ids.to(self.dev)

            pixel_values = self.processor(pil_img, return_tensors='pt').pixel_values.to(self.dev)

            outputs = self.model.generate(
                pixel_values,
                decoder_input_ids=decoder_input_ids,
                max_length=self.model.decoder.config.max_position_embeddings,
                early_stopping=True,
                pad_token_id=self.processor.tokenizer.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
                use_cache=True,
                num_beams=4,
                bad_words_ids=[[self.processor.tokenizer.unk_token_id]],
                return_dict_in_generate=True,
            )

            sequence = self.processor.batch_decode(outputs.sequences, skip_special_tokens=False)[0]
            sequence = sequence.replace(self.processor.tokenizer.eos_token, '')
            sequence = sequence.replace(self.processor.tokenizer.pad_token, '')
            if '<s_answer>' in sequence:
                answer = sequence.split('<s_answer>', 1)[1].strip()
            else:
                answer = sequence.strip()
            results.append(answer)

        return results

    def forward(self, image, question=None, task='qa'):
        if task != 'qa':
            raise ValueError('UniChartModel only supports task=qa')

        response = self.qa(image, question)
        if not isinstance(image, list):
            return response[0]
        return response


class SaliencyModel(BaseModel):
    name = 'saliency'

    def __init__(self, gpu_number=0,
                 path_checkpoint=f'{config.path_pretrained_models}/saliency_inspyrenet_plus_ultra'):
        from base_models.inspyrenet.saliency_transforms import get_transform
        from base_models.inspyrenet.InSPyReNet import InSPyReNet
        from base_models.inspyrenet.backbones.SwinTransformer import SwinB

        # These parameters are for the Plus Ultra LR model
        super().__init__(gpu_number)
        depth = 64
        pretrained = True
        base_size = [384, 384]
        kwargs = {'name': 'InSPyReNet_SwinB', 'threshold': 512}
        with HiddenPrints("Saliency"):
            model = InSPyReNet(SwinB(pretrained=pretrained, path_pretrained_models=config.path_pretrained_models),
                               [128, 128, 256, 512, 1024], depth, base_size, **kwargs)
            model.load_state_dict(torch.load(os.path.join(path_checkpoint, 'latest.pth'),
                                             map_location=torch.device('cpu')), strict=True)
        model = model.to(self.dev)
        model.eval()

        self.model = model
        self.transform_pil = transforms.ToPILImage()
        self.transform = get_transform({
            'static_resize': {'size': [384, 384]},
            'dynamic_resize': {'L': 1280},
            'tonumpy': None,
            'normalize': {'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]},
            'totensor': None
        })

    @torch.no_grad()
    def forward(self, image):
        image_t = self.transform({'image': self.transform_pil(image)})
        image_t['image_resized'] = image_t['image_resized'].unsqueeze(0).to(self.dev)
        image_t['image'] = image_t['image'].unsqueeze(0).to(self.dev)
        pred = self.model(image_t)['pred']
        pred_resized = F.interpolate(pred, image.shape[1:], mode='bilinear', align_corners=True)[0, 0]
        mask_foreground = pred_resized < 0.5
        image_masked = image.clone()
        image_masked[:, mask_foreground] = 0

        return image_masked


class YOLOTrackerModel(BaseModel):
    """
    YOLO12-based object detection and tracking model for robust video processing.
    Supports both single-frame detection and multi-frame tracking with ByteTrack.
    """
    name = 'yolo_tracker'
    requires_gpu = True

    def __init__(self, gpu_number=0, model_path='yolo12l.pt'):
        super().__init__(gpu_number)
        
        from ultralytics import YOLO
        
        with HiddenPrints("YOLOTracker"):
            self.model = YOLO(model_path)
            # Move to appropriate device
            if self.dev != 'cpu':
                self.model.to(self.dev)
        
        self.tracker_config = "bytetrack.yaml"
        self.conf_threshold = 0.25
        self.iou_threshold = 0.45
        
        # COCO class names for reference
        self.class_names = self.model.names
    
    @classmethod
    def list_processes(cls):
        return ['yolo_detect', 'yolo_track', 'yolo_tracker']

    @torch.no_grad()
    def forward(self, image_or_video, obj: str = None, process_name: str = 'yolo_detect',
                confidence_threshold: float = None, return_labels: bool = False,
                persist: bool = True, stream: bool = False):
        """
        Forward pass for YOLO detection/tracking.
        
        Parameters
        ----------
        image_or_video : torch.Tensor or str
            Image tensor [C, H, W] or video path for tracking
        obj : str
            Object class to filter for (optional, filters by class name)
        process_name : str
            'yolo_detect' for single image, 'yolo_track' for video tracking
        confidence_threshold : float
            Detection confidence threshold
        return_labels : bool
            Whether to return class labels along with boxes
        persist : bool
            For tracking: persist track IDs across frames
        stream : bool
            For tracking: use streaming mode for memory efficiency
            
        Returns
        -------
        boxes : torch.Tensor or list
            Detection boxes in [left, lower, right, upper] format
        """
        conf = confidence_threshold if confidence_threshold is not None else self.conf_threshold
        
        if process_name == 'yolo_track':
            return self._track_video(image_or_video, obj, conf, persist, stream, return_labels)
        else:
            return self._detect_image(image_or_video, obj, conf, return_labels)
    
    def _detect_image(self, image: torch.Tensor, obj: str = None, conf: float = 0.25,
                      return_labels: bool = False):
        """Detect objects in a single image."""
        import numpy as np
        from PIL import Image as PILImage
        
        # Convert tensor to format YOLO expects
        if isinstance(image, torch.Tensor):
            # [C, H, W] -> [H, W, C] and convert to numpy
            if image.max() <= 1.0:
                image_np = (image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            else:
                image_np = image.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
            pil_image = PILImage.fromarray(image_np)
        else:
            pil_image = image
        
        height = pil_image.height if hasattr(pil_image, 'height') else image_np.shape[0]
        
        # Run detection
        results = self.model.predict(
            source=pil_image,
            conf=conf,
            iou=self.iou_threshold,
            verbose=False
        )
        
        if len(results) == 0 or results[0].boxes is None or len(results[0].boxes) == 0:
            if return_labels:
                return torch.tensor([]).reshape(0, 4), []
            return torch.tensor([]).reshape(0, 4)
        
        boxes = results[0].boxes.xyxy.cpu()  # [x1, y1, x2, y2]
        classes = results[0].boxes.cls.cpu().int().tolist()
        confidences = results[0].boxes.conf.cpu().tolist()
        
        # Filter by object name if specified
        if obj is not None:
            obj_lower = obj.lower()
            filtered_indices = []
            for i, cls_id in enumerate(classes):
                class_name = self.class_names[cls_id].lower()
                if obj_lower in class_name or class_name in obj_lower:
                    filtered_indices.append(i)
            
            if len(filtered_indices) == 0:
                if return_labels:
                    return torch.tensor([]).reshape(0, 4), []
                return torch.tensor([]).reshape(0, 4)
            
            boxes = boxes[filtered_indices]
            classes = [classes[i] for i in filtered_indices]
            confidences = [confidences[i] for i in filtered_indices]
        
        # Convert to [left, lower, right, upper] format (origin at bottom-left)
        left = boxes[:, 0]
        right = boxes[:, 2]
        top = boxes[:, 1]
        bottom = boxes[:, 3]
        
        boxes_out = torch.stack([left, height - bottom, right, height - top], dim=1)
        
        if return_labels:
            labels = [self.class_names[cls_id] for cls_id in classes]
            return boxes_out, labels
        
        return boxes_out
    
    def _track_video(self, video_source, obj: str = None, conf: float = 0.25,
                     persist: bool = True, stream: bool = False, return_labels: bool = False):
        """
        Track objects across video frames using ByteTrack.
        
        Returns
        -------
        tracking_results : list of dict
            List containing tracking info per frame:
            {
                'frame_idx': int,
                'boxes': torch.Tensor,  # [N, 4] in [left, lower, right, upper] format
                'track_ids': list,       # Persistent track IDs
                'classes': list,         # Class names
                'confidences': list      # Detection confidences
            }
        """
        results = self.model.track(
            source=video_source,
            tracker=self.tracker_config,
            persist=persist,
            stream=stream,
            conf=conf,
            iou=self.iou_threshold,
            verbose=False
        )
        
        tracking_results = []
        
        for frame_idx, result in enumerate(results):
            frame_data = {
                'frame_idx': frame_idx,
                'boxes': torch.tensor([]).reshape(0, 4),
                'track_ids': [],
                'classes': [],
                'confidences': []
            }
            
            if result.boxes is not None and len(result.boxes) > 0:
                height = result.orig_shape[0]
                
                boxes = result.boxes.xyxy.cpu()
                classes = result.boxes.cls.cpu().int().tolist()
                confidences = result.boxes.conf.cpu().tolist()
                
                # Get track IDs if available
                if result.boxes.id is not None:
                    track_ids = result.boxes.id.cpu().int().tolist()
                else:
                    track_ids = list(range(len(boxes)))
                
                # Filter by object name if specified
                if obj is not None:
                    obj_lower = obj.lower()
                    filtered_indices = []
                    for i, cls_id in enumerate(classes):
                        class_name = self.class_names[cls_id].lower()
                        if obj_lower in class_name or class_name in obj_lower:
                            filtered_indices.append(i)
                    
                    if len(filtered_indices) > 0:
                        boxes = boxes[filtered_indices]
                        classes = [classes[i] for i in filtered_indices]
                        confidences = [confidences[i] for i in filtered_indices]
                        track_ids = [track_ids[i] for i in filtered_indices]
                    else:
                        tracking_results.append(frame_data)
                        continue
                
                # Convert to [left, lower, right, upper] format
                left = boxes[:, 0]
                right = boxes[:, 2]
                top = boxes[:, 1]
                bottom = boxes[:, 3]
                
                boxes_out = torch.stack([left, height - bottom, right, height - top], dim=1)
                
                frame_data['boxes'] = boxes_out
                frame_data['track_ids'] = track_ids
                frame_data['classes'] = [self.class_names[cls_id] for cls_id in classes]
                frame_data['confidences'] = confidences
            
            tracking_results.append(frame_data)
        
        return tracking_results
    
    def get_object_tracks(self, video_source, obj: str = None, conf: float = 0.25):
        """
        Get consolidated object tracks from a video.
        
        Returns
        -------
        tracks : dict
            Dictionary mapping track_id to list of {frame_idx, box, class, confidence}
        """
        tracking_results = self._track_video(video_source, obj, conf)
        
        tracks = {}
        for frame_data in tracking_results:
            for i, track_id in enumerate(frame_data['track_ids']):
                if track_id not in tracks:
                    tracks[track_id] = []
                tracks[track_id].append({
                    'frame_idx': frame_data['frame_idx'],
                    'box': frame_data['boxes'][i].tolist(),
                    'class': frame_data['classes'][i],
                    'confidence': frame_data['confidences'][i]
                })
        
        return tracks

