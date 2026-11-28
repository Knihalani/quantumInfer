def main():
 import torch
 x=torch.randn(8,device='cuda')+1
 return {'ok':float(x.sum()),'dev':torch.cuda.get_device_name()}
