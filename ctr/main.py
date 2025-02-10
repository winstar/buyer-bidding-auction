import os
import sys
import datetime
import random
import logging

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from itertools import islice

import torch
import torch.nn as nn
import torch.utils.data

import utils.model as Model
import utils.config as config
import utils.loader as Data

def setup_seed(seed):
    """
    Setup random seed for reproducibility.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def get_model(model_name, feature_nums, field_nums, latent_dims):
    """
    Get CTR prediction model instance.

    Args:
        model_name (str): Name of the model.
        feature_nums (int): Number of features.
        field_nums (int): Number of fields.
        latent_dims (int): Dimension of latent factors.

    Returns:
        model: CTR prediction model instance.
    """
    if model_name == 'OPNN':
        return Model.OuterPNN(feature_nums, field_nums, latent_dims)
    else:
        print("Model not found!")


def map_fm(line):
    return line.strip().split(',')


def get_dataset(args):
    """
    Load and preprocess dataset.

    Args:
        args (argparse.Namespace): Command-line arguments.

    Returns:
        tuple: Train, validation, test data, field numbers, and feature numbers.
    """
    data_path = args.data_path + args.dataset_type + args.campaign_id

    # click + winning price + hour + time_fraction + timestamp
    train_data = pd.read_csv(os.path.join(data_path, 'train.bid.txt'), header=None).values
    field_nums = train_data.shape[1] - 5  # 17

    val_data = pd.read_csv(os.path.join(data_path, 'test.bid.txt'), header=None).values

    test_data = pd.read_csv(os.path.join(data_path, 'test.bid.txt'), header=None).values

    with open(os.path.join(data_path, 'feat.bid.txt')) as feat_f:
        feature_nums = int(list(islice(feat_f, 0, 1))[0].replace('\n', ''))

    return train_data, val_data, test_data, field_nums, feature_nums


def train(model, optimizer, data_loader, loss, device):
    """
    Train the model for one epoch.

    Args:
        model (torch.nn.Module): CTR prediction model.
        optimizer (torch.optim.Optimizer): Optimizer.
        data_loader (torch.utils.data.DataLoader): Data loader.
        loss (torch.nn.Module): Loss function.
        device (torch.device): Device to run training on.

    Returns:
        float: Average training loss.
    """
    model.train()  # Convert to training mode
    total_loss = 0  # Total training loss
    intervals = 0  # Record the number of batches
    for i, (features, labels) in enumerate(data_loader):
        # Add dimension to label
        features, labels = features.long().to(device), torch.unsqueeze(labels, 1).to(device)
        # Input to model
        y = model(features)
        # Calculate loss
        train_loss = loss(y, labels.float())

        model.zero_grad()
        train_loss.backward()
        optimizer.step()
        total_loss += train_loss.item()  # Take the scalar value in the tensor, if you return train_loss directly, it is likely to cause GPU out of memory

        intervals += 1

    return total_loss / intervals


def test(model, data_loader, loss, device):
    """
    Evaluate the model.

    Args:
        model (torch.nn.Module): CTR prediction model.
        data_loader (torch.utils.data.DataLoader): Data loader.
        loss (torch.nn.Module): Loss function.
        device (torch.device): Device to run evaluation on.

    Returns:
        tuple: AUC score and average loss.
    """
    model.eval()  # Convert to validation mode
    targets, predicts = list(), list()  # Real labels and prediction lists
    intervals = 0  # Record the number of batches
    total_test_loss = 0  # Total test loss

    # No parameter update
    with torch.no_grad():
        for features, labels in data_loader:
            # Increase data dimension
            features, labels = features.long().to(device), torch.unsqueeze(labels, 1).to(device)
            # Input to model
            y = model(features)
            # Calculate loss
            test_loss = loss(y, labels.float())
            # Add the true value of the current batch to the true label value
            targets.extend(labels.tolist())  # The extend() function is used to append multiple values from another sequence to the end of the list at one time (extend the original list with a new list).
            # Add the predicted value of the current batch to the predicted label value
            predicts.extend(y.tolist())
            intervals += 1
            total_test_loss += test_loss.item()

    return roc_auc_score(targets, predicts), total_test_loss / intervals  # Calculate AUC


def submission(model, data_loader, device):
    """
    Generate predictions for submission.

    Args:
        model (torch.nn.Module): CTR prediction model.
        data_loader (torch.utils.data.DataLoader): Data loader.
        device (torch.device): Device to run predictions on.

    Returns:
        tuple: Predictions and AUC score.
    """
    model.eval()
    targets, predicts = list(), list()
    with torch.no_grad():
        for features, labels in data_loader:
            features, labels = features.long().to(device), torch.unsqueeze(labels, 1).to(device)
            y = model(features)

            targets.extend(labels.tolist())  # The extend() function is used to append multiple values from another sequence to the end of the list at one time (extend the original list with a new list).
            predicts.extend(y.tolist())

    return predicts, roc_auc_score(targets, predicts)


def main(model, model_name, train_data_loader, val_data_loader, test_data_loader, optimizer, loss, device, args):
    """
    Main training and evaluation loop.

    Args:
        model (torch.nn.Module): CTR prediction model.
        model_name (str): Name of the model.
        train_data_loader (torch.utils.data.DataLoader): Training data loader.
        val_data_loader (torch.utils.data.DataLoader): Validation data loader.
        test_data_loader (torch.utils.data.DataLoader): Test data loader.
        optimizer (torch.optim.Optimizer): Optimizer.
        loss (torch.nn.Module): Loss function.
        device (torch.device): Device to run training on.
        args (argparse.Namespace): Command-line arguments.

    Returns:
        list: Test predictions.
    """
    valid_aucs = []  # Validation set AUC
    valid_losses = []  # Validation loss
    early_stop_index = 0  # early stop index
    is_early_stop = False  # early stop flag

    start_time = datetime.datetime.now()

    for epoch in range(args.epoch):
        # For each epoch
        torch.cuda.empty_cache()  # Clean up useless cuda intermediate variable cache

        train_start_time = datetime.datetime.now()
        # Train
        train_average_loss = train(model, optimizer, train_data_loader, loss, device)
        # Only the parameters of the last 5 models will be saved here
        torch.save(model.state_dict(), os.path.join(args.save_param_dir, args.campaign_id, model_name + str(
            np.mod(epoch, args.early_stop_iter)) + '.pth'))
        # Validation
        auc, valid_loss = test(model, val_data_loader, loss, device)
        valid_aucs.append(auc)
        valid_losses.append(valid_loss)

        train_end_time = datetime.datetime.now()
        logger.info(
            'Model {}, epoch {}, train loss {}, val auc {}, val loss {} [{}s]'.format(model_name,
                                                                                      epoch,
                                                                                      train_average_loss,
                                                                                      auc, valid_loss,
                                                                                      (train_end_time - train_start_time).seconds))

        if eva_stopping(valid_aucs, valid_losses, args.early_stop_type, args):
            early_stop_index = np.mod(epoch - args.early_stop_iter + 1, args.early_stop_iter)
            is_early_stop = True
            break

    end_time = datetime.datetime.now()

    if is_early_stop:
        # If early stop, the test phase will use the previous optimal parameters
        test_model = get_model(model_name, feature_nums, field_nums, args.latent_dims).to(device)
        load_path = os.path.join(args.save_param_dir, args.campaign_id, model_name + str(
            early_stop_index) + '.pth')

        test_model.load_state_dict(torch.load(load_path, map_location=device))  # Load optimal parameters
    else:
        test_model = model

    test_predicts, test_auc = submission(test_model, test_data_loader, device)
    torch.save(test_model.state_dict(),
               os.path.join(args.save_param_dir, args.campaign_id, model_name + 'best.pth'))  # Store optimal parameters

    logger.info('Model {}, test auc {} [total time: {}s]'.format(model_name, test_auc,
                                                                 (end_time - start_time).seconds))

    # Delete redundant model parameters recorded during training
    for i in range(args.early_stop_iter):
        os.remove(os.path.join(args.save_param_dir, args.campaign_id, model_name + str(i) + '.pth'))

    return test_predicts


def eva_stopping(valid_aucs, valid_losses, type, args):
    """
    Check for early stopping.

    Args:
        valid_aucs (list): List of validation AUC scores.
        valid_losses (list): List of validation losses.
        type (str): Early stopping type ('auc' or 'loss').
        args (argparse.Namespace): Command-line arguments.

    Returns:
        bool: True if early stopping criteria are met, False otherwise.
    """
    # Early stopping judgment function
    if type == 'auc':
        if len(valid_aucs) >= args.early_stop_iter:
            auc_campare_arrs = [valid_aucs[-i] < valid_aucs[-i - 1] for i in range(1, args.early_stop_iter)]
            auc_div_mean = sum([abs(valid_aucs[-i] - valid_aucs[-i - 1]) for i in
                                range(1, args.early_stop_iter)]) / args.early_stop_iter

            if (False not in auc_campare_arrs) or (auc_div_mean <= args.auc_epsilon):
                return True
    else:
        # If the current training round is greater than or equal to 5
        if len(valid_losses) >= args.early_stop_iter:
            # Compare the size of the last 5 values with each other
            loss_compare_arrs = [valid_losses[-i] > valid_losses[-i - 1] for i in range(1, args.early_stop_iter)]
            # Calculate the average progress (judgment convergence)
            loss_div_mean = sum([abs(valid_losses[-i] - valid_losses[-i - 1]) for i in
                                 range(1, args.early_stop_iter)]) / args.early_stop_iter

            if (False not in loss_compare_arrs) or (loss_div_mean <= args.loss_epsilon):
                return True

    return False


# Used to pre-train traditional prediction click-through rate models
if __name__ == '__main__':
    args = config.init_parser()
    # Get dataset
    train_data, val_data, test_data, field_nums, feature_nums = get_dataset(args)

    # Create storage log address
    log_dirs = [args.save_log_dir, args.save_log_dir + args.campaign_id]
    for log_dir in log_dirs:
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)

    # Create model log address
    param_dirs = [args.save_param_dir, args.save_param_dir + args.campaign_id]
    for param_dir in param_dirs:
        if not os.path.exists(param_dir):
            os.makedirs(param_dir)

    # Set random number seed
    setup_seed(args.seed)

    logging.basicConfig(level=logging.DEBUG,
                        filename=os.path.join(args.save_log_dir, args.campaign_id, 'output.log'),
                        datefmt='%Y/%m/%d %H:%M:%S',
                        format='%(asctime)s - %(name)s - %(levelname)s - %(lineno)d - %(module)s - %(message)s')

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(logging.INFO)
    logger.addHandler(stream_handler)

    # click + winning price + hour + time_fraction + timestamp
    # Create data generator
    test_dataset = Data.libsvm_dataset(test_data[:, 5:], test_data[:, 0])
    test_data_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1024, num_workers=2)

    val_dataset = Data.libsvm_dataset(val_data[:, 5:], val_data[:, 0])
    val_data_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1024, num_workers=2)

    loss = nn.BCELoss()

    device = torch.device(args.device)  # Specify running device

    choose_models = [args.ctr_model]
    logger.info(args.campaign_id)
    logger.info('Models ' + ','.join(choose_models) + ' have been trained')

    test_predict_arr_dicts = {}
    for model_name in choose_models:
        test_predict_arr_dicts.setdefault(model_name, [])

    # click + winning price + hour + time_fraction + timestamp
    train_dataset = Data.libsvm_dataset(train_data[:, 5:], train_data[:, 0])
    train_data_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, num_workers=2)

    for model_name in choose_models:
        model = get_model(model_name, feature_nums, field_nums, args.latent_dims).to(device)

        optimizer = torch.optim.Adam(params=model.parameters(), lr=args.learning_rate,
                                     weight_decay=args.weight_decay)

        current_model_test_predicts = main(model, model_name, train_data_loader, val_data_loader, test_data_loader,
                                           optimizer, loss, device, args)

        test_predict_arr_dicts[model_name].append(current_model_test_predicts)

        # submission
        for key in test_predict_arr_dicts.keys():
            submission_path = os.path.join('results')  # Folder location to store ctr prediction results

            if not os.path.exists(submission_path):
                os.mkdir(submission_path)

            # Test set submission
            final_sub = np.mean(test_predict_arr_dicts[key], axis=0)
            test_pred_df = pd.DataFrame(data=final_sub)
            test_pred_df.to_csv(os.path.join(submission_path, key + '_test_submission.csv'), header=None)

            final_auc = roc_auc_score(test_data[:, 0: 1].tolist(), final_sub.reshape(-1, 1).tolist())
            day_aucs = [[final_auc]]
            day_aucs_df = pd.DataFrame(data=day_aucs)
            day_aucs_df.to_csv(os.path.join(submission_path, key + '_auc.csv'), header=None)

            if args.dataset_type == 'train/':
                logger.info('Model {}, dataset {}, campain {}, test auc {}\n'.format(key, args.dataset_type,
                                                                                     args.campaign_id, final_auc))
            else:
                logger.info('Model {}, dataset {}, test auc {}\n'.format(key, args.dataset_type, final_auc))
