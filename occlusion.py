
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from os.path import join as opj
from torch.autograd import Variable

def run_occlusion_area_analysis(args,model_dict, img, meta, area_masks, ground_truth, occlusion_value=0, normalize=False,verbose=False):
    if not isinstance(img, torch.Tensor):
        img_tensor = torch.tensor(img, dtype=torch.float32).to(args.device)
    else:
        img_tensor = img.to(args.device)
    if not isinstance(meta, torch.Tensor):
        meta_tensor = torch.tensor(meta, dtype=torch.float32).to(args.device)
    else:
        meta_tensor = meta.to(args.device)
    ## Unoccluded prediction
    with torch.no_grad(): 
        feat = model_dict["B"](img_tensor.unsqueeze(0))
        unoccluded_output = model_dict["A"](feat)
        #unoccluded_output = model(img_tensor.unsqueeze(0),meta=meta_tensor.unsqueeze(0))
        unoccluded_prob = torch.sigmoid(unoccluded_output.squeeze(1))
        if ground_truth ==1:
            unoccluded_prob_corr = unoccluded_prob
        else:
            unoccluded_prob_corr = 1.0 - unoccluded_prob
       
    if verbose:
        print(f"[Unoccluded prediction] {unoccluded_prob}, ground_truth: {ground_truth}")
  
    # Initialize relevance map
    relevance_map = torch.zeros_like(img_tensor.squeeze(0), device = args.device)
    for idx, area_mask in enumerate(area_masks):
        area_mask = torch.tensor(area_mask, dtype=torch.float32).squeeze(0).to(args.device)
        # Create occluded image by replacing masked area with occlusion_value
        img_occluded = img_tensor * (1 - area_mask) + occlusion_value * area_mask
        with torch.no_grad():
            feat = model_dict["B"](img_occluded.unsqueeze(0))
            occluded_output = model_dict["A"](feat)
            #occluded_output = model(img_occluded.unsqueeze(0),meta=meta_tensor.unsqueeze(0))
            occluded_prob = torch.sigmoid(occluded_output.squeeze(1))
            if ground_truth ==1:
                occluded_prob_corr = occluded_prob
            else:
                occluded_prob_corr = 1.0 - occluded_prob
           
        # MAE-style relevance: difference in prediction
        #delta = abs(occluded_output.squeeze().item() - unoccluded_output.squeeze().item())
        delta = occluded_prob_corr.item() - unoccluded_prob_corr.item()
        # print(f'occluded_output:{occluded_output.squeeze().item()}')
        # print(f'unoccluded_output:{unoccluded_output.squeeze().item()}')
        relevance_map[area_mask == 1] = delta
        if verbose: 
            print(f"Area_{idx+1}, Delta_MAE={delta:.4f}, Occluded MAE={occluded_acc:.4f},Unoccluded MAE={unoccluded_acc:.4f}")
    
    relevance_map = relevance_map.cpu().numpy()
    relevance_map = np.maximum(relevance_map, 0)
  
    return relevance_map

def run_occlusion_sensitivity_analysis(args, model_dict, img, meta,area_masks, ground_truth,occlusion_value=0,postprocess='abs', verbose=False):
    if not isinstance(img, torch.Tensor):
        img_tensor = torch.tensor(img, dtype=torch.float32).to(args.device)
    else:
        img_tensor = img.to(args.device)
    if not isinstance(meta, torch.Tensor):
        meta_tensor = torch.tensor(meta, dtype=torch.float32).to(args.device)
    else:
        meta_tensor = meta.to(args.device)
    X_ = Variable(img_tensor.unsqueeze(0), requires_grad=True)
    meta_ = Variable(meta_tensor.unsqueeze(0), requires_grad=True) 
    # Forward pass: assume model outputs a single scalar value.
    feat = model_dict["B"](X_)
    output = model_dict["A"](feat)
    if verbose:
        print(f"Unoccluded prediction: {output.item():.4f}, Ground truth: {ground_truth:.4f}")
    # model.zero_grad() 
    grad_weight = torch.tensor(ground_truth, dtype=torch.float32, device=X_.device).unsqueeze(0)
    output.backward(gradient=grad_weight)
    sensitivity_map = X_.grad.data[0].cpu().numpy().squeeze(0)  # shape: (C, H, W)
    filtered_sensitivity_map = np.zeros(sensitivity_map.shape, dtype=np.float32)
    for idx, area_mask in enumerate(area_masks):
        mask = torch.tensor(area_mask, dtype=torch.float32).squeeze(0)
        filtered_sensitivity_map[mask.cpu().numpy() == 1] = sensitivity_map[mask.cpu().numpy() == 1]
    if postprocess == 'abs':  # as in Simonyan et al. (2014)
        return np.abs(filtered_sensitivity_map)
    elif postprocess == 'square':  # as in Montavon et al. (2018)
        return filtered_sensitivity_map**2
    elif postprocess is None:
        return filtered_sensitivity_map

def occlusion_area_analysis(args,model_dict, dataset, area_masks, occlusion_value=0, verbose=False):
    for module in model_dict:
        model_dict[module].load_state_dict(torch.load(opj(args.save_dir, 'finetune'+module+".pth")))
    relevance_maps = []
    for i in range(len(dataset)):
        img, ground_truth,meta = dataset[i]
        relevance_map = run_occlusion_area_analysis(
            args=args,
            model_dict=model_dict,
            img=img[1,:],
            meta = meta,
            area_masks=area_masks,
            ground_truth=ground_truth,
            occlusion_value=occlusion_value,
            verbose=verbose
        )
        #print(f'relevance_maps_len:{len(relevance_maps)}')
        relevance_maps.append(relevance_map)
    mean_relevance_map = np.mean(np.stack(relevance_maps), axis=0)
    return mean_relevance_map

def occlusion_sensitivity_analysis(args,model_dict, dataset, area_masks, occlusion_value=0,verbose=False):
    for module in model_dict:
        model_dict[module].load_state_dict(torch.load(opj(args.save_dir, 'finetune'+module+".pth")))
    relevance_maps = []
    for i in range(len(dataset)):
        img, ground_truth, meta = dataset[i]
        relevance_map = run_occlusion_sensitivity_analysis(
            args=args,
            model_dict=model_dict,
            img=img[1,:],
            meta = meta,
            area_masks=area_masks, 
            ground_truth=ground_truth,
            occlusion_value=occlusion_value,
            verbose=verbose
        )
        #print(f'relevance_maps_len:{len(relevance_maps)}')
        relevance_maps.append(relevance_map)
    mean_relevance_map = np.mean(np.stack(relevance_maps), axis=0)
    return mean_relevance_map

