from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor


DEFAULT_PROMPTS: Dict[str, List[str]] = {
    "normal": [
        "a normal highway scene with vehicles driving safely",
        "vehicles moving normally on an expressway",
        "smooth traffic flow on a clear highway",
        "a highway road without accidents or obstacles",
        "normal cars driving in the correct direction",
    ],
    "pedestrian_walk": [
        "a pedestrian walking on the highway lane",
        "a person crossing an expressway lane",
        "a small pedestrian appearing on a highway road",
        "a person walking near fast moving vehicles on a highway",
    ],
    "vehicle_uturn": [
        "a vehicle making a U-turn across highway lanes",
        "a car turning around on an expressway",
        "a vehicle rotating and changing to the opposite direction on a highway",
        "a dangerous U-turn maneuver in highway traffic",
    ],
    "wrong_way": [
        "a vehicle driving against the traffic direction on a highway",
        "a car moving in the opposite direction of other vehicles",
        "wrong-way driving on an expressway lane",
        "a vehicle facing oncoming traffic on a highway",
    ],
    "stopped_vehicle": [
        "a vehicle stopped in a highway lane",
        "a disabled car blocking an expressway lane",
        "a stationary vehicle in the middle of moving highway traffic",
        "a car stopped abnormally while other vehicles are moving",
    ],
    "vehicle_collision": [
        "two vehicles collided on a highway",
        "a traffic crash between cars on an expressway",
        "damaged vehicles with road debris after a collision",
        "vehicles crashed together and blocking highway lanes",
        "a car crash scene with dust and broken parts on the road",
    ],
    "object_collision": [
        "a vehicle crashed into a roadside object",
        "a car hit a barrier on a highway",
        "a vehicle collided with a traffic cone or guardrail",
        "a car hitting an obstacle with impact debris on the expressway",
    ],
    "non_motor_vehicle": [
        "a bicycle appearing on a highway lane",
        "an electric bike moving on an expressway",
        "a non motor vehicle entering a highway road",
        "a small two-wheeled vehicle on a highway",
    ],
    "vehicle_fire": [
        "a vehicle on fire with visible flames on a highway",
        "a burning car with visible flames",
        "fire coming from a vehicle engine on an expressway",
        "orange flames and black smoke from a burning vehicle",
    ],
    "rollover": [
        "an overturned vehicle on a highway",
        "a car lying on its side after a rollover",
        "a truck rolled over and blocking the road",
        "a vehicle flipped over on an expressway",
    ],
    "congestion": [
        "traffic congestion on a highway",
        "a long queue of slow vehicles on an expressway",
        "dense stopped traffic blocking highway lanes",
        "many vehicles moving slowly in a traffic jam",
    ],
    "road_obstacle": [
        "debris lying on a highway lane",
        "an object blocking an expressway lane",
        "a fallen object on the road surface",
        "small road debris appearing in a traffic lane",
    ],
}

LOCAL_PROMPTS: Dict[str, List[str]] = {
    "pedestrian_walk": ["pedestrian", "person", "walking", "crossing", "highway lane", "small human"],
    "vehicle_uturn": ["U-turn", "turning car", "rotating vehicle", "across lanes", "opposite direction"],
    "wrong_way": ["wrong direction", "opposite lane", "oncoming vehicle", "against traffic"],
    "stopped_vehicle": ["stopped vehicle", "stationary car", "disabled car", "blocking lane", "low motion"],
    "vehicle_collision": ["collision", "car crash", "damaged cars", "road debris", "broken parts", "accident scene"],
    "object_collision": ["barrier crash", "guardrail", "traffic cone", "hit object", "impact debris", "roadside object"],
    "non_motor_vehicle": ["bicycle", "electric bike", "two-wheeled vehicle", "non motor vehicle"],
    "vehicle_fire": ["fire", "visible flames", "orange flames", "burning vehicle", "black smoke with fire"],
    "rollover": ["rollover", "overturned vehicle", "vehicle on side", "flipped car"],
    "congestion": ["traffic jam", "slow vehicles", "dense traffic", "vehicle queue", "stopped traffic"],
    "road_obstacle": ["road debris", "fallen object", "object on lane", "blocked lane", "small obstacle"],
}

BEHAVIOR_PROMPTS: List[str] = [
    "normal highway vehicle motion",
    "a target stopped for a long time",
    "a target moving in the wrong direction",
    "a pedestrian moving on a highway",
    "a target entering a dangerous lane area",
    "an unstable abnormal trajectory",
]


class TextPromptEncoder:
    """Frozen CLIP text encoder for global, local and behavior prompts."""

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch16",
        device: Optional[str] = None,
        prompts: Optional[Dict[str, List[str]]] = None,
        local_prompts: Optional[Dict[str, List[str]]] = None,
    ):
        self.model_name = model_name
        self.device = self._resolve_device(device)
        self.prompts = prompts or DEFAULT_PROMPTS
        self.local_prompts = local_prompts or LOCAL_PROMPTS
        self.class_names = list(self.prompts.keys())
        try:
            self.processor = CLIPProcessor.from_pretrained(model_name, local_files_only=True)
            self.model = CLIPModel.from_pretrained(model_name, local_files_only=True).to(self.device)
        except OSError:
            self.processor = CLIPProcessor.from_pretrained(model_name)
            self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad = False

    @staticmethod
    def _resolve_device(device: Optional[str]) -> torch.device:
        if device is None or device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    @torch.no_grad()
    def _encode_text_list(self, texts: List[str]) -> torch.Tensor:
        model_device = next(self.model.parameters()).device
        self.device = model_device
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(model_device)
        text_features = self.model.get_text_features(**inputs)
        return F.normalize(text_features, dim=-1).cpu()

    @torch.no_grad()
    def encode_prompts(self) -> torch.Tensor:
        return self.encode_all()["global_text_features"]

    @torch.no_grad()
    def encode_all(self) -> Dict[str, object]:
        global_embeddings = []
        for class_name in self.class_names:
            text_features = self._encode_text_list(self.prompts[class_name])
            class_feature = F.normalize(text_features.mean(dim=0, keepdim=True), dim=-1)
            global_embeddings.append(class_feature)

        local_features = {}
        for class_name, phrases in self.local_prompts.items():
            local_features[class_name] = self._encode_text_list(phrases)

        behavior_features = self._encode_text_list(BEHAVIOR_PROMPTS)
        return {
            "global_text_features": torch.cat(global_embeddings, dim=0),
            "local_text_features": local_features,
            "behavior_text_features": behavior_features,
        }
