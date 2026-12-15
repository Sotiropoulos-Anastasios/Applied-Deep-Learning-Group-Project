"""Architecture metadata for the original fixed AHEPA CNNs (legacy saved runs)."""
import json
from math import ceil
def describe(model,c,h,k=3,drop=.25,ap=4,mlp_hidden=0,weighted=None):
    widths=[8,16] if model=='shallow' else [8,16,24,32]; layers=[]; cin=c; size=h
    for i,cout in enumerate(widths,1):
        layers.append(dict(layer=f'Block {i}: Conv2d',in_channels=cin,out_channels=cout,kernel=f'{k} x {k}',stride=1,padding=k//2,output=f'{cout} x {size} x {size}',activation='ReLU + mask',parameters=cout*(cin*k*k+1)))
        if model=='residual':
            layers.append(dict(layer=f'Block {i}: Conv2d + skip',in_channels=cout,out_channels=cout,kernel=f'{k} x {k}',stride=1,padding=k//2,output=f'{cout} x {size} x {size}',activation='Residual add; ReLU + mask',parameters=cout*(cout*k*k+1)))
            if cin!=cout:layers.append(dict(layer=f'Block {i}: skip projection',in_channels=cin,out_channels=cout,kernel='1 x 1',stride=1,padding=0,output=f'{cout} x {size} x {size}',activation='Linear',parameters=cout*(cin+1)))
        size=ceil(size/2); layers.append(dict(layer=f'Block {i}: masked average pool',in_channels=cout,out_channels=cout,kernel='2 x 2',stride=2,padding=0,output=f'{cout} x {size} x {size}',activation='ceil_mode=True',parameters=0));cin=cout
    layers.extend([dict(layer='Masked adaptive average pool',output=f'{cin} x {ap} x {ap}',parameters=0),dict(layer='Flatten + dropout',output=str(cin*ap*ap),activation=f'Dropout {drop:g}',parameters=0),dict(layer='Linear output',in_channels=cin*ap*ap,out_channels=1,output='1 logit',activation='Sigmoid for scores only',parameters=cin*ap*ap+1)])
    if mlp_hidden:
        d=cin*ap*ap
        layers[-1:]=[dict(layer='MLP hidden',in_channels=d,out_channels=mlp_hidden,output=str(mlp_hidden),activation=f'ReLU + dropout {drop:g}',parameters=(d+1)*mlp_hidden),dict(layer='Linear output',in_channels=mlp_hidden,out_channels=1,output='1 logit',activation='Sigmoid for scores only',parameters=mlp_hidden+1)]
    return dict(mlp_hidden=mlp_hidden,input_channels=c,input_height=h,input_width=h,input_shape=f'{c} x {h} x {h}',kernel_size=k,conv_stride=1,conv_padding=k//2,filters=' → '.join(map(str,widths)),conv_layers=len(widths)*(2 if model=='residual' else 1),residual_blocks=len(widths) if model=='residual' else 0,skip_projection='1 x 1 when channels differ' if model=='residual' else 'None',pool_type='Masked average; ceil mode',pool_kernel=2,pool_stride=2,pool_stages=len(widths),adaptive_pool_size=ap,flatten_features=cin*ap*ap,dropout=drop,activation='ReLU',normalization_layers='None',optimizer='AdamW',loss='BCEWithLogitsLoss',checkpoint_monitor='Minimum training-weighted validation BCE' if weighted else 'Minimum unweighted validation BCE',architecture=' → '.join(f"{l['layer']} [{l['output']}]" for l in layers),layers_json=json.dumps(layers,ensure_ascii=False),n_parameters=sum(l['parameters'] for l in layers))

def legacy_description(cfg):
    hz=float(cfg['max_hz']); h=round((hz-.5)/.25)+1
    c=19 if cfg.get('channel_mode','electrodes')=='electrodes' else 6
    out=describe(cfg['model'],c,h,k=int(cfg.get('kernel_size',3)),drop=float(cfg.get('dropout',.25)),ap=int(cfg.get('adaptive_pool_size',4)))
    out.update(frequency_domain=f'0.5–{hz:g} Hz × 0.5–{hz:g} Hz',f1_min_hz=.5,f2_min_hz=.5,f1_max_hz=hz,f2_max_hz=hz,frequency_resolution_hz=.25,sum_frequency_max_hz=min(2*hz,45),architecture_provenance='Recovered from known original AHEPA model definition and saved configuration')
    return out
