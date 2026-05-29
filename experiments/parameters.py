from sklearn.metrics import roc_auc_score, mean_squared_error, mean_absolute_error, precision_recall_curve, auc, r2_score
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F
import torch.distributed as dist
import dgl
import numpy as np
import random
import pandas as pd
import os
import datetime

def set_random_seed(seed=10):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

def collate_molgraphs(data):
    smiles, graphs, labels, mask = map(list, zip(*data))
    batched_graph = dgl.batch(graphs)
    batched_graph.set_n_initializer(dgl.init.zero_initializer)
    batched_graph.set_e_initializer(dgl.init.zero_initializer)
    labels = torch.tensor(np.array(labels))
    mask = torch.tensor(np.array(mask))
    return smiles, batched_graph, labels, mask

def pos_weight(train_set, classification_num):
    smiles, graphs, labels, mask = map(list, zip(*train_set))
    labels = np.array(labels)
    pos_weights = []
    for task in range(classification_num):
        num_pos = 0
        num_neg = 0
        for i in labels[:, task]:
            if i == 1:
                num_pos += 1
            if i == 0:
                num_neg += 1
        weight = num_neg / (num_pos + 1e-8)
        pos_weights.append(weight)
    pos_weights_tensor = torch.tensor(pos_weights)
    return pos_weights_tensor

class EarlyStopping(object):
    def __init__(self, pretrained_model='None', mode='higher', patience=10, filename=None, task_name="None"):
        if filename is None:
            task_name = task_name
            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = './checkpoints/{}_early_stop_{}.pth'.format(task_name, timestamp)

        assert mode in ['higher', 'lower']
        self.mode = mode
        if self.mode == 'higher':
            self._check = self._check_higher
        else:
            self._check = self._check_lower

        self.patience = patience
        self.counter = 0
        self.filename = filename
        self.best_score = None
        self.early_stop = False
        self.pretrained_model = pretrained_model

    def _check_higher(self, score, prev_best_score):
        return (score > prev_best_score)

    def _check_lower(self, score, prev_best_score):
        return (score < prev_best_score)

    def step(self, score, model):
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model)
        elif self._check(score, self.best_score):
            self.best_score = score
            self.save_checkpoint(model)
            self.counter = 0
        else:
            self.counter += 1
            print(
                'EarlyStopping counter: {} out of {}'.format(self.counter, self.patience))
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop

    def step_without_save(self, score):
        if self.best_score is None:
            self.best_score = score
        elif self._check(score, self.best_score):
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            print(
                'EarlyStopping counter: {} out of {}'.format(self.counter, self.patience))
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop

    def save_checkpoint(self, model):
        '''Saves model when the metric on the validation set gets improved.'''
        os.makedirs(os.path.dirname(self.filename), exist_ok=True)  # Ensure directory exists
        torch.save({'model_state_dict': model.state_dict()}, self.filename)

    def load_checkpoint(self, model):
        '''Load model saved with early stopping.'''
        model.load_state_dict(torch.load(self.filename, map_location=torch.device('cpu'))['model_state_dict'])

    def load_pretrained_model(self, model):
        pretrained_parameters = ['gnn_layers.0.graph_conv_layer.weight',
                                 'gnn_layers.0.graph_conv_layer.h_bias',
                                 'gnn_layers.0.graph_conv_layer.loop_weight',
                                 'gnn_layers.0.res_connection.weight',
                                 'gnn_layers.0.res_connection.bias',
                                 'gnn_layers.0.bn_layer.weight',
                                 'gnn_layers.0.bn_layer.bias',
                                 'gnn_layers.0.bn_layer.running_mean',
                                 'gnn_layers.0.bn_layer.running_var',
                                 'gnn_layers.0.bn_layer.num_batches_tracked',
                                 'gnn_layers.1.graph_conv_layer.weight',
                                 'gnn_layers.1.graph_conv_layer.h_bias',
                                 'gnn_layers.1.graph_conv_layer.loop_weight',
                                 'gnn_layers.1.res_connection.weight',
                                 'gnn_layers.1.res_connection.bias',
                                 'gnn_layers.1.bn_layer.weight',
                                 'gnn_layers.1.bn_layer.bias',
                                 'gnn_layers.1.bn_layer.running_mean',
                                 'gnn_layers.1.bn_layer.running_var',
                                 'gnn_layers.1.bn_layer.num_batches_tracked']
        if torch.cuda.is_available():
            pretrained_model = torch.load('../model/'+self.pretrained_model)
        else:
            pretrained_model = torch.load('../model/'+self.pretrained_model, map_location=torch.device('cpu'))
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_model['model_state_dict'].items() if k in pretrained_parameters}
        model_dict.update(pretrained_dict)
        model.load_state_dict(pretrained_dict, strict=False)
 
    def load_model_attention(self, model):
        pretrained_parameters = ['gnn_layers.0.graph_conv_layer.weight',
                                 'gnn_layers.0.graph_conv_layer.h_bias',
                                 'gnn_layers.0.graph_conv_layer.loop_weight',
                                 'gnn_layers.0.res_connection.weight',
                                 'gnn_layers.0.res_connection.bias',
                                 'gnn_layers.0.bn_layer.weight',
                                 'gnn_layers.0.bn_layer.bias',
                                 'gnn_layers.0.bn_layer.running_mean',
                                 'gnn_layers.0.bn_layer.running_var',
                                 'gnn_layers.0.bn_layer.num_batches_tracked',
                                 'gnn_layers.1.graph_conv_layer.weight',
                                 'gnn_layers.1.graph_conv_layer.h_bias',
                                 'gnn_layers.1.graph_conv_layer.loop_weight',
                                 'gnn_layers.1.res_connection.weight',
                                 'gnn_layers.1.res_connection.bias',
                                 'gnn_layers.1.bn_layer.weight',
                                 'gnn_layers.1.bn_layer.bias',
                                 'gnn_layers.1.bn_layer.running_mean',
                                 'gnn_layers.1.bn_layer.running_var',
                                 'gnn_layers.1.bn_layer.num_batches_tracked',
                                 'weighted_sum_readout.atom_weighting_specific.0.0.weight',
                                 'weighted_sum_readout.atom_weighting_specific.0.0.bias',
                                 'weighted_sum_readout.atom_weighting_specific.1.0.weight',
                                 'weighted_sum_readout.atom_weighting_specific.1.0.bias',
                                 'weighted_sum_readout.atom_weighting_specific.2.0.weight',
                                 'weighted_sum_readout.atom_weighting_specific.2.0.bias',
                                 'weighted_sum_readout.atom_weighting_specific.3.0.weight',
                                 'weighted_sum_readout.atom_weighting_specific.3.0.bias',
                                 'weighted_sum_readout.atom_weighting_specific.4.0.weight',
                                 'weighted_sum_readout.atom_weighting_specific.4.0.bias',
                                 'weighted_sum_readout.atom_weighting_specific.5.0.weight',
                                 'weighted_sum_readout.atom_weighting_specific.5.0.bias',
                                 'weighted_sum_readout.shared_weighting.0.weight',
                                 'weighted_sum_readout.shared_weighting.0.bias',
                                 ]
        if torch.cuda.is_available():
            pretrained_model = torch.load('../model/' + self.pretrained_model)
        else:
            pretrained_model = torch.load('../model/' + self.pretrained_model, map_location=torch.device('cpu'))
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_model['model_state_dict'].items() if k in pretrained_parameters}
        model_dict.update(pretrained_dict)
        model.load_state_dict(pretrained_dict, strict=False)


class Meter(object):
    """Track and summarize model performance on a dataset for
    (multi-label) binary classification."""
    def __init__(self):
        self.mask = []
        self.y_pred = []
        self.y_true = []

    def update(self, y_pred, y_true, mask):
        self.y_pred.append(y_pred.detach().cpu())
        self.y_true.append(y_true.detach().cpu())
        self.mask.append(mask.detach().cpu())

    def compute_roc_auc(self):
        mask = torch.cat(self.mask, dim=0)
        y_pred = torch.cat(self.y_pred, dim=0)
        y_true = torch.cat(self.y_true, dim=0)
        y_pred = torch.sigmoid(y_pred)
        n_tasks = y_true.shape[1]
        scores = []
        for task in range(n_tasks):
            task_w = mask[:, task]
            task_y_true = y_true[:, task][task_w != 0].numpy()
            task_y_pred = y_pred[:, task][task_w != 0].numpy()

            if len(task_y_true) == 0:
                scores.append(0.5)
                continue

            valid_mask = ~(np.isnan(task_y_true) | np.isnan(task_y_pred))
            task_y_true = task_y_true[valid_mask]
            task_y_pred = task_y_pred[valid_mask]

            if len(task_y_true) == 0:
                scores.append(0.5)
                continue

            if len(np.unique(task_y_true)) < 2:
                scores.append(0.5)
                continue

            unique_labels = np.unique(task_y_true)
            is_binary = len(unique_labels) == 2 and set(unique_labels).issubset({0.0, 1.0})

            if not is_binary:
                scores.append(0.5)
                continue

            scores.append(round(roc_auc_score(task_y_true, task_y_pred), 4))
        return scores

    def return_pred_true(self):
        mask = torch.cat(self.mask, dim=0)
        y_pred = torch.cat(self.y_pred, dim=0)
        y_true = torch.cat(self.y_true, dim=0)
        y_pred = torch.sigmoid(y_pred)
        return y_pred, y_true

    def compute_l1_loss(self, reduction):
        mask = torch.cat(self.mask, dim=0)
        y_pred = torch.cat(self.y_pred, dim=0)
        y_true = torch.cat(self.y_true, dim=0)
        n_tasks = y_true.shape[1]
        scores = []
        for task in range(n_tasks):
            task_w = mask[:, task]
            task_y_true = y_true[:, task][task_w != 0].numpy()
            task_y_pred = y_pred[:, task][task_w != 0].numpy()

            valid_mask = ~(np.isnan(task_y_true) | np.isnan(task_y_pred))
            task_y_true = task_y_true[valid_mask]
            task_y_pred = task_y_pred[valid_mask]

            if len(task_y_true) == 0:
                scores.append(0.0)
                continue

            scores.append(F.l1_loss(torch.tensor(task_y_true), torch.tensor(task_y_pred), reduction=reduction).item())
        return scores

    def compute_rmse(self):
        mask = torch.cat(self.mask, dim=0)
        y_pred = torch.cat(self.y_pred, dim=0)
        y_true = torch.cat(self.y_true, dim=0)
        n_data, n_tasks = y_true.shape
        scores = []
        for task in range(n_tasks):
            task_w = mask[:, task]
            task_y_true = y_true[:, task][task_w != 0].numpy()
            task_y_pred = y_pred[:, task][task_w != 0].numpy()

            valid_mask = ~(np.isnan(task_y_true) | np.isnan(task_y_pred))
            task_y_true = task_y_true[valid_mask]
            task_y_pred = task_y_pred[valid_mask]

            if len(task_y_true) == 0:
                scores.append(0.0)
                continue

            task_y_pred = torch.tensor(task_y_pred)
            task_y_true = torch.tensor(task_y_true)
            scores.append(np.sqrt(F.mse_loss(task_y_pred, task_y_true).cpu().item()))
        return scores

    def compute_mae(self):
        mask = torch.cat(self.mask, dim=0)
        y_pred = torch.cat(self.y_pred, dim=0)
        y_true = torch.cat(self.y_true, dim=0)
        n_data, n_tasks = y_true.shape
        scores = []
        for task in range(n_tasks):
            task_w = mask[:, task]
            task_y_true = y_true[:, task][task_w != 0].numpy()
            task_y_pred = y_pred[:, task][task_w != 0].numpy()

            valid_mask = ~(np.isnan(task_y_true) | np.isnan(task_y_pred))
            task_y_true = task_y_true[valid_mask]
            task_y_pred = task_y_pred[valid_mask]

            if len(task_y_true) == 0:
                scores.append(0.0)
                continue

            scores.append(mean_absolute_error(task_y_true, task_y_pred))
        return scores

    def compute_r2(self):
        mask = torch.cat(self.mask, dim=0)
        y_pred = torch.cat(self.y_pred, dim=0)
        y_true = torch.cat(self.y_true, dim=0)
        n_data, n_tasks = y_true.shape
        scores = []
        for task in range(n_tasks):
            task_w = mask[:, task]
            task_y_true = y_true[:, task][task_w != 0].numpy()
            task_y_pred = y_pred[:, task][task_w != 0].numpy()

            valid_mask = ~(np.isnan(task_y_true) | np.isnan(task_y_pred))
            task_y_true = task_y_true[valid_mask]
            task_y_pred = task_y_pred[valid_mask]

            if len(task_y_true) < 2 or len(task_y_pred) < 2:
                scores.append(0.0)
                continue

            r2 = r2_score(task_y_true, task_y_pred)
            scores.append(round(r2, 4))
        return scores

    def compute_spearman(self):
        mask = torch.cat(self.mask, dim=0)
        y_pred = torch.cat(self.y_pred, dim=0)
        y_true = torch.cat(self.y_true, dim=0)
        n_data, n_tasks = y_true.shape
        scores = []
        for task in range(n_tasks):
            task_w = mask[:, task]
            task_y_true = y_true[:, task][task_w != 0].numpy()
            task_y_pred = y_pred[:, task][task_w != 0].numpy()

            valid_mask = ~(np.isnan(task_y_true) | np.isnan(task_y_pred))
            task_y_true = task_y_true[valid_mask]
            task_y_pred = task_y_pred[valid_mask]

            if len(task_y_true) < 2 or len(task_y_pred) < 2:
                scores.append(0.0)
                continue

            if len(np.unique(task_y_true)) == 1 or len(np.unique(task_y_pred)) == 1:
                scores.append(0.0)
                continue

            task_y_true = np.asarray(task_y_true, dtype=np.float64).flatten()
            task_y_pred = np.asarray(task_y_pred, dtype=np.float64).flatten()

            try:
                spearman_corr, _ = spearmanr(task_y_true, task_y_pred)
                if np.isnan(spearman_corr):
                    scores.append(0.0)
                    continue
                scores.append(round(spearman_corr, 4))
            except Exception:
                scores.append(0.0)
        return scores

    def compute_rmae(self):
        mask = torch.cat(self.mask, dim=0)
        y_pred = torch.cat(self.y_pred, dim=0)
        y_true = torch.cat(self.y_true, dim=0)
        n_data, n_tasks = y_true.shape
        scores = []
        for task in range(n_tasks):
            task_w = mask[:, task]
            task_y_true = y_true[:, task][task_w != 0].numpy()
            task_y_pred = y_pred[:, task][task_w != 0].numpy()

            valid_mask = ~(np.isnan(task_y_true) | np.isnan(task_y_pred))
            task_y_true = task_y_true[valid_mask]
            task_y_pred = task_y_pred[valid_mask]

            if len(task_y_true) < 1 or len(task_y_pred) < 1:
                scores.append(0.0)
                continue

            mae = mean_absolute_error(task_y_true, task_y_pred)
            mean_abs_true = np.mean(np.abs(task_y_true))
            if mean_abs_true == 0:
                scores.append(0.0)
                continue
            else:
                rmae = mae / mean_abs_true
                scores.append(round(rmae, 4))
        return scores

    def compute_pr_auc(self):
        mask = torch.cat(self.mask, dim=0)
        y_pred = torch.cat(self.y_pred, dim=0)
        y_true = torch.cat(self.y_true, dim=0)
        y_pred = torch.sigmoid(y_pred)
        n_tasks = y_true.shape[1]
        scores = []
        for task in range(n_tasks):
            task_w = mask[:, task]
            task_y_true = y_true[:, task][task_w != 0].numpy()
            task_y_pred = y_pred[:, task][task_w != 0].numpy()

            valid_mask = ~(np.isnan(task_y_true) | np.isnan(task_y_pred))
            task_y_true = task_y_true[valid_mask]
            task_y_pred = task_y_pred[valid_mask]

            if len(task_y_true) == 0:
                scores.append(0.0)
                continue

            if len(np.unique(task_y_true)) < 2:
                scores.append(0.5)
                continue

            unique_labels = np.unique(task_y_true)
            is_binary = len(unique_labels) == 2 and set(unique_labels).issubset({0.0, 1.0})

            if not is_binary:
                scores.append(0.5)
                continue

            precision, recall, _thresholds = precision_recall_curve(task_y_true, task_y_pred)
            scores.append(auc(recall, precision))
        return scores

    def compute_metric(self, metric_name, reduction='mean'):
        assert metric_name in ['roc_auc', 'l1', 'rmse', 'mae', 'roc_prc', 'r2', 'spearman', 'rmae', 'return_pred_true'], \
            'Expect metric name to be "roc_auc", "l1", "rmse", "mae", "roc_prc", "r2", "spearman", "rmae", "return_pred_true", got {}'.format(metric_name)
        assert reduction in ['mean', 'sum']
        if metric_name == 'roc_auc':
            return self.compute_roc_auc()
        if metric_name == 'l1':
            return self.compute_l1_loss(reduction)
        if metric_name == 'rmse':
            return self.compute_rmse()
        if metric_name == 'mae':
            return self.compute_mae()
        if metric_name == 'roc_prc':
            return self.compute_pr_auc()
        if metric_name == 'r2':
            return self.compute_r2()
        if metric_name == 'spearman':
            return self.compute_spearman()
        if metric_name == 'rmae':
            return self.compute_rmae()
        if metric_name == 'return_pred_true':
            return self.return_pred_true()


def unwrap_ddp_model(model):
    return model.module if hasattr(model, "module") else model


def run_a_train_epoch_heterogeneous(
        args,
        epoch,
        model,
        data_loader,
        classification_loss_fns,
        regression_loss_fn,
        optimizer,
        awl,
        contrastive_criterion=None,
        molecular_augmentation=None,
):
    model.train()
    if molecular_augmentation is not None:
        molecular_augmentation.train()
    train_meter_c = Meter()
    train_meter_r = Meter()
    total_loss_value = 0

    for batch_id, batch_data in enumerate(data_loader):
        smiles, batched_graph, labels, mask = batch_data
        mask = mask.float().to(args.device)
        labels = labels.float().to(args.device)
        batched_graph = batched_graph.to(args.device)
        atom_feats = batched_graph.ndata.pop(args.atom_data_field).float().to(args.device)

        logits = model(batched_graph, atom_feats)
        labels = labels.type_as(logits).to(args.device)

        if args.task_class == 'classification_regression':
            logits_c = logits[:,:args.classification_num]
            labels_c = labels[:,:args.classification_num]
            mask_c = mask[:,:args.classification_num]

            logits_r = logits[:,args.classification_num:]
            labels_r = labels[:,args.classification_num:]
            mask_r = mask[:,args.classification_num:]

            losses = []
            for i in range(args.num_tasks_in_use):
                if i < args.classification_num:
                    logits_task = logits[:, i].unsqueeze(1)
                    labels_task = labels[:, i].unsqueeze(1)
                    mask_task = mask[:, i].unsqueeze(1)
                    loss_sup = torch.mean(classification_loss_fns[i](logits_task, labels_task) * (mask_task != 0).float())
                    task_loss = loss_sup
                else:
                    logits_task = logits[:, i].unsqueeze(1)
                    labels_task = labels[:, i].unsqueeze(1)
                    mask_task = mask[:, i].unsqueeze(1)
                    loss_sup = torch.mean(regression_loss_fn(logits_task, labels_task) * (mask_task != 0).float())
                    task_loss = loss_sup
                losses.append(task_loss)

            train_meter_c.update(logits_c, labels_c, mask_c)
            train_meter_r.update(logits_r, labels_r, mask_r)

        elif args.task_class == 'classification':
            losses = []
            for i in range(args.num_tasks_in_use):
                logits_task = logits[:, i]
                labels_task = labels[:, i]
                mask_task = mask[:, i]
                loss_sup = torch.mean(classification_loss_fns[i](logits_task, labels_task) * (mask_task != 0).float())
                task_loss = loss_sup
                losses.append(task_loss)

            train_meter_c.update(logits, labels, mask)

        else:  # regression
            losses = []
            for i in range(args.num_tasks_in_use):
                logits_task = logits[:, i]
                labels_task = labels[:, i]
                mask_task = mask[:, i]
                loss_sup = torch.mean(regression_loss_fn(logits_task, labels_task) * (mask_task != 0).float())
                task_loss = loss_sup
                losses.append(task_loss)

            train_meter_r.update(logits, labels, mask)

        contrastive_loss = None
        if args.use_contrastive and contrastive_criterion is not None and molecular_augmentation is not None:
            model_for_views = unwrap_ddp_model(model)
            view1_data, view2_data = molecular_augmentation(
                batched_graph,
                atom_feats,
                q=args.magnetic_q if args.use_magnetic else None,
            )
            z1, z2 = model_for_views.forward_contrastive(view1_data, view2_data)
            contrastive_loss = contrastive_criterion(z1, z2)

        total_loss = awl(losses, contrastive_loss=contrastive_loss)
        total_loss_value += total_loss.item()

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        del batched_graph, mask, labels, atom_feats, logits, total_loss
        
    if args.task_class == 'classification_regression':
        train_score = np.mean(train_meter_c.compute_metric(args.classification_metric_name) +
                              train_meter_r.compute_metric(args.regression_metric_name))
        print('epoch {:d}/{:d}, training {} {:.4f}'.format(
            epoch + 1, args.num_epochs, 'r2+auc', train_score))
    elif args.task_class == 'classification':
        train_score = np.mean(train_meter_c.compute_metric(args.classification_metric_name))
        print('epoch {:d}/{:d}, training {} {:.4f}'.format(
            epoch + 1, args.num_epochs, args.classification_metric_name, train_score))
    else:
        train_score = np.mean(train_meter_r.compute_metric(args.regression_metric_name))
        print('epoch {:d}/{:d}, training {} {:.4f}'.format(
            epoch + 1, args.num_epochs, args.regression_metric_name, train_score))

    return total_loss_value

def run_an_eval_epoch_heterogeneous_generate_weight(args, model, data_loader):
    model.eval()
    atom_list_all = []
    with torch.no_grad():
        for batch_id, batch_data in enumerate(data_loader):
            print("batch: {}/{}".format(batch_id+1, len(data_loader)))
            smiles, batched_graph, labels, mask = batch_data
            labels = labels.float().to(args.device)
            atom_feats = batched_graph.ndata.pop(args.atom_data_field).float().to(args.device)
            logits, atom_weight_list = model(batched_graph, atom_feats)
            for atom_weight in atom_weight_list:
                atom_list_all.append(atom_weight[args.select_task_index])
    task_name = args.select_task_list[0]
    atom_weight_list = pd.DataFrame(atom_list_all, columns=['atom_weight'])
    atom_weight_list.to_csv(task_name+"_atom_weight.csv", index=None)


def generate_chemical_environment(args, model, data_loader):
    model.eval()
    atom_list_all = []
    with torch.no_grad():
        for batch_id, batch_data in enumerate(data_loader):
            print("batch: {}/{}".format(batch_id + 1, len(data_loader)))
            smiles, batched_graph, labels, mask = batch_data
            print(batched_graph.ndata[args.atom_data_field][1])
            atom_feats = batched_graph.ndata.pop(args.atom_data_field).float().to(args.device)
            logits, atom_weight_list = model(batched_graph, atom_feats)
            print('after training:', batched_graph.ndata['h'][1])

def run_an_eval_epoch_heterogeneous_tdc(args, model, data_loader):
    model.eval()
    eval_meter_c = Meter()
    eval_meter_r = Meter()
    with torch.no_grad():
        for batch_id, batch_data in enumerate(data_loader):
            smiles, batched_graph, labels, mask = batch_data
            labels = labels.float().to(args.device)
            mask = mask.float().to(args.device)
            atom_feats = batched_graph.ndata.pop(args.atom_data_field).float().to(args.device)
            logits = model(batched_graph, atom_feats)
            labels = labels.type_as(logits).to(args.device)

            if args.task_class == 'classification_regression':
                logits_c = logits[:, :args.classification_num]
                labels_c = labels[:, :args.classification_num]
                mask_c = mask[:, :args.classification_num]
                logits_r = logits[:, args.classification_num:]
                labels_r = labels[:, args.classification_num:]
                mask_r = mask[:, args.classification_num:]
                eval_meter_c.update(logits_c, labels_c, mask_c)
                eval_meter_r.update(logits_r, labels_r, mask_r)
                del smiles, batched_graph, mask, labels, atom_feats, logits_c, logits_r, labels_c, labels_r, mask_c, mask_r
                torch.cuda.empty_cache()
            elif args.task_class == 'classification':
                eval_meter_c.update(logits, labels, mask)
                del smiles, batched_graph, mask, labels, atom_feats, logits
                torch.cuda.empty_cache()
            else:
                eval_meter_r.update(logits, labels, mask)
                del smiles, batched_graph, mask, labels, atom_feats, logits
                torch.cuda.empty_cache()

    if hasattr(args, 'distributed') and args.distributed:
        if args.task_class in ['classification_regression', 'classification']:
            def gather_meter(meter):
                if not meter.y_pred: return
                local_pred = torch.cat(meter.y_pred, dim=0).to(args.device)
                local_true = torch.cat(meter.y_true, dim=0).to(args.device)
                local_mask = torch.cat(meter.mask, dim=0).to(args.device)
                
                preds_list = [torch.zeros_like(local_pred) for _ in range(dist.get_world_size())]
                trues_list = [torch.zeros_like(local_true) for _ in range(dist.get_world_size())]
                masks_list = [torch.zeros_like(local_mask) for _ in range(dist.get_world_size())]
                
                dist.all_gather(preds_list, local_pred)
                dist.all_gather(trues_list, local_true)
                dist.all_gather(masks_list, local_mask)
                
                meter.y_pred = [p.cpu() for p in preds_list]
                meter.y_true = [t.cpu() for t in trues_list]
                meter.mask =  [m.cpu() for m in masks_list]

            gather_meter(eval_meter_c)

        if args.task_class in ['classification_regression', 'regression']:
            def gather_meter_r(meter):
                if not meter.y_pred: return
                local_pred = torch.cat(meter.y_pred, dim=0).to(args.device)
                local_true = torch.cat(meter.y_true, dim=0).to(args.device)
                local_mask = torch.cat(meter.mask, dim=0).to(args.device)
                
                preds_list = [torch.zeros_like(local_pred) for _ in range(dist.get_world_size())]
                trues_list = [torch.zeros_like(local_true) for _ in range(dist.get_world_size())]
                masks_list = [torch.zeros_like(local_mask) for _ in range(dist.get_world_size())]
                
                dist.all_gather(preds_list, local_pred)
                dist.all_gather(trues_list, local_true)
                dist.all_gather(masks_list, local_mask)
                
                meter.y_pred = [p.cpu() for p in preds_list]
                meter.y_true = [t.cpu() for t in trues_list]
                meter.mask = [m.cpu() for m in masks_list]

            gather_meter_r(eval_meter_r)

    results = []
    if args.task_class == 'classification_regression':
        class_scores = eval_meter_c.compute_metric(args.classification_metric_name)
        results.extend(class_scores)

        for i, task_name in enumerate(args.select_task_name[args.classification_num:]):
            if task_name in args.tdc_task_metrics:
                metric_name = args.tdc_task_metrics[task_name]
                temp_meter = Meter()
                temp_meter.y_pred = [pred[:, i:i+1] for pred in eval_meter_r.y_pred]
                temp_meter.y_true = [true[:, i:i+1] for true in eval_meter_r.y_true]
                temp_meter.mask = [m[:, i:i+1] for m in eval_meter_r.mask]
                score = temp_meter.compute_metric(metric_name)
                results.extend(score)
            else:
                temp_meter = Meter()
                temp_meter.y_pred = [pred[:, i:i+1] for pred in eval_meter_r.y_pred]
                temp_meter.y_true = [true[:, i:i+1] for true in eval_meter_r.y_true]
                temp_meter.mask = [m[:, i:i+1] for m in eval_meter_r.mask]
                score = temp_meter.compute_metric('r2')
                results.extend(score)
    elif args.task_class == 'classification':
        results = eval_meter_c.compute_metric(args.classification_metric_name)
    else:  # regression only
        for i, task_name in enumerate(args.select_task_name):
            if task_name in args.tdc_task_metrics:
                metric_name = args.tdc_task_metrics[task_name]
                temp_meter = Meter()
                temp_meter.y_pred = [pred[:, i:i+1] for pred in eval_meter_r.y_pred]
                temp_meter.y_true = [true[:, i:i+1] for true in eval_meter_r.y_true]
                temp_meter.mask = [m[:, i:i+1] for m in eval_meter_r.mask]
                score = temp_meter.compute_metric(metric_name)
                results.extend(score)
            else:
                temp_meter = Meter()
                temp_meter.y_pred = [pred[:, i:i+1] for pred in eval_meter_r.y_pred]
                temp_meter.y_true = [true[:, i:i+1] for true in eval_meter_r.y_true]
                temp_meter.mask = [m[:, i:i+1] for m in eval_meter_r.mask]
                score = temp_meter.compute_metric('r2')
                results.extend(score)

    return results

def run_an_eval_epoch_heterogeneous(args, model, data_loader):
    model.eval()
    eval_meter_c = Meter()
    eval_meter_r = Meter()
    with torch.no_grad():
        for batch_id, batch_data in enumerate(data_loader):
            smiles, batched_graph, labels, mask = batch_data
            labels = labels.float().to(args.device)
            mask = mask.float().to(args.device)
            atom_feats = batched_graph.ndata.pop(args.atom_data_field).float().to(args.device)
            logits = model(batched_graph, atom_feats)
            labels = labels.type_as(logits).to(args.device)
            if args.task_class == 'classification_regression':
                logits_c = logits[:, :args.classification_num]
                labels_c = labels[:, :args.classification_num]
                mask_c = mask[:, :args.classification_num]

                logits_r = logits[:, args.classification_num:]
                labels_r = labels[:, args.classification_num:]
                mask_r = mask[:, args.classification_num:]
                eval_meter_c.update(logits_c, labels_c, mask_c)
                eval_meter_r.update(logits_r, labels_r, mask_r)
                del smiles, batched_graph,  mask, labels, atom_feats, logits_c, logits_r, labels_c, labels_r, mask_c, mask_r
                torch.cuda.empty_cache()
            elif args.task_class == 'classification':
                eval_meter_c.update(logits, labels, mask)
                del smiles, batched_graph,  mask, labels, atom_feats,  logits
                torch.cuda.empty_cache()
            else:
                eval_meter_r.update(logits, labels, mask)
                del smiles, batched_graph,  mask, labels, atom_feats, logits
                torch.cuda.empty_cache()

        if hasattr(args, 'distributed') and args.distributed:
            if args.task_class in ['classification_regression', 'classification']:
                def gather_meter(meter):
                    if not meter.y_pred: return
                    local_pred = torch.cat(meter.y_pred, dim=0).to(args.device)
                    local_true = torch.cat(meter.y_true, dim=0).to(args.device)
                    local_mask = torch.cat(meter.mask, dim=0).to(args.device)
                    
                    preds_list = [torch.zeros_like(local_pred) for _ in range(dist.get_world_size())]
                    trues_list = [torch.zeros_like(local_true) for _ in range(dist.get_world_size())]
                    masks_list = [torch.zeros_like(local_mask) for _ in range(dist.get_world_size())]
                    
                    dist.all_gather(preds_list, local_pred)
                    dist.all_gather(trues_list, local_true)
                    dist.all_gather(masks_list, local_mask)
                    
                    meter.y_pred = [p.cpu() for p in preds_list]
                    meter.y_true = [t.cpu() for t in trues_list]
                    meter.mask =  [m.cpu() for m in masks_list]

                gather_meter(eval_meter_c)

            if args.task_class in ['classification_regression', 'regression']:
                def gather_meter_r(meter):
                    if not meter.y_pred: return
                    local_pred = torch.cat(meter.y_pred, dim=0).to(args.device)
                    local_true = torch.cat(meter.y_true, dim=0).to(args.device)
                    local_mask = torch.cat(meter.mask, dim=0).to(args.device)
                    
                    preds_list = [torch.zeros_like(local_pred) for _ in range(dist.get_world_size())]
                    trues_list = [torch.zeros_like(local_true) for _ in range(dist.get_world_size())]
                    masks_list = [torch.zeros_like(local_mask) for _ in range(dist.get_world_size())]
                    
                    dist.all_gather(preds_list, local_pred)
                    dist.all_gather(trues_list, local_true)
                    dist.all_gather(masks_list, local_mask)
                    
                    meter.y_pred = [p.cpu() for p in preds_list]
                    meter.y_true = [t.cpu() for t in trues_list]
                    meter.mask = [m.cpu() for m in masks_list]

                gather_meter_r(eval_meter_r)

        if args.task_class == 'classification_regression':
            return eval_meter_c.compute_metric(args.classification_metric_name) + \
                   eval_meter_r.compute_metric(args.regression_metric_name)
        elif args.task_class == 'classification':
            return eval_meter_c.compute_metric(args.classification_metric_name)
        else:
            return eval_meter_r.compute_metric(args.regression_metric_name)
