import copy
import numpy as np
import pandas as pd
import torch
from torch import nn

class Encoder(nn.Module):
    def __init__(self,n,c):
        super().__init__()
        d=c['d_model'];self.weight=nn.Parameter(torch.randn(n,d)*.02)
        self.bias=nn.Parameter(torch.randn(n,d)*.02)
        self.mask_token=nn.Parameter(torch.randn(n,d)*.02)
        layer=nn.TransformerEncoderLayer(d,c['heads'],dim_feedforward=2*d,dropout=0,batch_first=True)
        self.encoder=nn.TransformerEncoder(layer,c['layers'],enable_nested_tensor=False)
        # Initialize layers independently rather than leaving cloned identical weights.
        for p in self.encoder.parameters():
            if p.dim()>1:nn.init.xavier_uniform_(p)
        self.head=nn.Linear(d,1)
    def forward(self,x,mask=None):
        t=x[:,:,None]*self.weight+self.bias
        if mask is not None:t=torch.where(mask[:,:,None],self.mask_token[None,:,:],t)
        z=self.encoder(t)
        return self.head(z).squeeze(-1),z.mean(dim=1)

def train_encoder(train,tune,c,out):
    torch.manual_seed(c['seed']);torch.set_num_threads(c['threads'])
    device=('cuda' if torch.cuda.is_available() else 'cpu') if c['compute_device']=='auto' else c['compute_device']
    model=Encoder(train.shape[1],c).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=c['learning_rate'])
    a=torch.tensor(train);v=torch.tensor(tune)
    gen=torch.Generator().manual_seed(c['seed']+1)
    fixed=torch.rand(v.shape,generator=gen)<c['mask_fraction'];fixed[~fixed.any(dim=1),0]=True
    best=float('inf');history=[]
    for epoch in range(c['epochs']):
        model.train();total=0;count=0
        for ids in torch.randperm(len(a)).split(c['batch_size']):
            x=a[ids].to(device);mask=torch.rand_like(x)<c['mask_fraction'];mask[~mask.any(dim=1),0]=True
            pred,_=model(x,mask);loss=((pred-x)[mask]**2).mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
            total+=loss.item()*len(x);count+=len(x)
        model.eval();vl=0;vn=0
        with torch.no_grad():
            for ids in torch.arange(len(v)).split(c['batch_size']):
                x=v[ids].to(device);mask=fixed[ids].to(device);pred,_=model(x,mask)
                vl+=((pred-x)[mask]**2).sum().item();vn+=mask.sum().item()
        vl/=vn;history.append({'epoch':epoch+1,'training_loss':total/count,'tuning_loss':vl})
        if vl<best:best=vl;state=copy.deepcopy(model.state_dict())
        print('Transformer epoch',epoch+1,'tuning loss',vl,flush=True)
    model.load_state_dict(state)
    torch.save({'state':{k:v.cpu() for k,v in state.items()},'n':train.shape[1]},out/'transformer.pt')
    pd.DataFrame(history).to_csv(out/'transformer_history.csv',index=False)
    return model,device

def encode(model,x,device):
    model.eval();out=[]
    with torch.no_grad():
        for b in np.array_split(x,max(1,int(np.ceil(len(x)/128)))):
            out.append(model(torch.tensor(b,dtype=torch.float32,device=device))[1].cpu().numpy())
    return np.concatenate(out)

def load_encoder(c,out):
    checkpoint=torch.load(out/'transformer.pt',map_location='cpu',weights_only=True)
    m=Encoder(checkpoint['n'],c);m.load_state_dict(checkpoint['state']);return m,'cpu'
