import numpy as np
import torch
import torch.nn.functional as F
from utils import validate, model_parameter_vector, resolve_device
import copy
from nodes import Node
from collections import defaultdict
from typing import Dict, Optional
##############################################################################
# General client function 
##############################################################################

def receive_server_model(args, client_nodes, central_node):

    for idx in range(len(client_nodes)):
        if ('fedlaw' in args.server_method) or ('fedawa' in args.server_method):
            client_nodes[idx].model.load_param(copy.deepcopy(central_node.model.get_param(clone = True)))
            
        else:
            client_nodes[idx].model.load_state_dict(copy.deepcopy(central_node.model.state_dict()))

    return client_nodes

def Client_update(args, client_nodes, central_node):
    '''
    client update functions
    '''
    # clients receive the server model 
    client_nodes = receive_server_model(args, client_nodes, central_node)

    graph_delta_dict: Optional[Dict[int, torch.Tensor]] = None
    if getattr(args, "enable_node_graph_agg", 0) == 1:
        graph_delta_dict = {}

    # update the global model
    if args.client_method == 'local_train':
        client_losses = []
        for i in range(len(client_nodes)):
            epoch_losses = []
            for epoch in range(args.E):
                loss = client_localTrain(args, client_nodes[i])
                epoch_losses.append(loss)
            client_losses.append(sum(epoch_losses)/len(epoch_losses))
            train_loss = sum(client_losses)/len(client_losses)

            if graph_delta_dict is not None:
                delta_h = extract_graph_delta(args, client_nodes[i], central_node)
                if delta_h is not None:
                    graph_delta_dict[i] = delta_h.detach()
            

    elif args.client_method == 'fedprox':
        global_model_param = copy.deepcopy(list(central_node.model.parameters()))
        client_losses = []
        for i in range(len(client_nodes)):
            epoch_losses = []
            for epoch in range(args.E):
                loss = client_fedprox(global_model_param, args, client_nodes[i])
                epoch_losses.append(loss)
            client_losses.append(sum(epoch_losses)/len(epoch_losses))
            train_loss = sum(client_losses)/len(client_losses)

            if graph_delta_dict is not None:
                delta_h = extract_graph_delta(args, client_nodes[i], central_node)
                if delta_h is not None:
                    graph_delta_dict[i] = delta_h.detach()

   
    else:
        raise ValueError('Undefined server method...')


    return client_nodes, train_loss, graph_delta_dict


def _get_anchor_batch(node):
    data, _ = next(iter(node.local_data))
    device = resolve_device(node.args)
    return data.to(device)


@torch.no_grad()
def _extract_node_matrix(model, x: torch.Tensor) -> Optional[torch.Tensor]:
    model.eval()
    try:
        out = model(x, return_node_emb=True)
    except TypeError:
        return None

    if not (isinstance(out, (tuple, list)) and len(out) == 2):
        return None

    _, node_emb = out  # (B, N, D)
    return node_emb.mean(dim=0)  # (N, D)


def extract_graph_delta(args, node, central_node) -> Optional[torch.Tensor]:
    """
    ΔH = H_local - H_global, where H is mean node embedding on an anchor batch.
    Returned shape: (N, D)
    """
    x = _get_anchor_batch(node)

    # snapshot global model for stable H_global
    device = resolve_device(args)
    # global_model = copy.deepcopy(central_node.model).to(device)
    # 先把模型抽成 state_dict 再拷贝，绝对不会报错
    global_model = central_node.model.__class__(
    graph_num_nodes=central_node.model.graph_num_nodes,
    graph_node_dim=central_node.model.graph_node_dim,
    enable_node_graph_agg=central_node.model.enable_node_graph_agg
    ).to(device)
    global_model.load_state_dict(
        copy.deepcopy(central_node.model.state_dict())
    )

    with torch.no_grad():
        H_global = _extract_node_matrix(global_model, x)
        H_local = _extract_node_matrix(node.model, x)

    if H_global is None or H_local is None:
        return None
    return H_local - H_global

def Client_validate(args, client_nodes):
    '''
    client validation functions, for testing local personalization
    '''
    client_acc = []
    for idx in range(len(client_nodes)):
        acc = validate(args, client_nodes[idx])
        # print('client ', idx, ', after  training, acc is', acc)
        client_acc.append(acc)
    avg_client_acc = sum(client_acc) / len(client_acc)
    # print("client personalization acc is ", client_acc)
    # exit()
    return avg_client_acc,client_acc




def DKL(_p, _q):
    # print(_p)
    # print(_q)
    # print(_p.log())
    # print(_q.log())
    # print(_p.log() - _q.log())
    return  torch.sum(_p * (_p.log() - _q.log()), dim=-1)


# Vanilla local training
def client_localTrain(args, node, loss = 0.0):
    node.model.train()

    loss = 0.0
    train_loader = node.local_data  # iid
    for idx, (data, target) in enumerate(train_loader):
        # zero_grad
        node.optimizer.zero_grad()
        # train model
        device = resolve_device(args)
        data, target = data.to(device), target.to(device)
        # if "para" in args.server_method:
        #     output_local = node.model.forward_with_param(data.cuda(), node.model.get_param().cuda())
        # else:

        output_local = node.model(data)

        loss_local =  F.cross_entropy(output_local, target)
        loss_local.backward()
        loss = loss + loss_local.item()
        node.optimizer.step()

    return loss/len(train_loader)


# FedProx
def client_fedprox(global_model_param, args, node, loss = 0.0):
    node.model.train()
    # for name, param in node.model.named_parameters():
    #     if "layers.4" in name:
    #         param.requires_grad = False
    loss = 0.0
    train_loader = node.local_data  # iid
    for idx, (data, target) in enumerate(train_loader):
        # zero_grad
        node.optimizer.zero_grad()
        # train model
        device = resolve_device(args)
        data, target = data.to(device), target.to(device)
        output_local = node.model(data)

        loss_local =  F.cross_entropy(output_local, target)
        loss_local.backward()
        loss = loss + loss_local.item()
        # fedprox update
        node.optimizer.step(global_model_param)

    return loss/len(train_loader)
