import numpy as np
import scipy.io as sio
import os
import glob
import re
def load_data_with_labels(dataset):
    """
    Load feature files and parse Tx (true label) and Px (predicted label).
    """
    features_dir = f"{dataset}/features_512_mat"
    classifier_fc_params_path = f"{dataset}/classifier_fc_params.mat"
    
    # Load the classifier weight matrix.
    classifier_fc_params = sio.loadmat(classifier_fc_params_path)['fc_weight']
    
    # Find all feature files.
    feature_files = glob.glob(os.path.join(features_dir, 'feature_*_T*_P*.mat'))
    def extract_feature_number(filename):
        """Extract the feature index from a file name."""
        match = re.search(r'feature_(\d+)_', filename)
        if match:
            return int(match.group(1))
        return 0  # Return zero if no index can be extracted.

    feature_files.sort(key=extract_feature_number)
    features_512_map = []
    true_labels = []    # Store true labels.
    pred_labels = []    # Store predicted labels.
    
    for feature_file in feature_files:
        # Parse label information from the file name.
        filename = os.path.basename(feature_file)
        # Extract T2 and P3 from a name such as "feature_1_T2_P3.mat".
        parts = filename.replace('.mat', '').split('_')
        true_label = int(parts[2][1:])  # Extract the number after T.
        pred_label = int(parts[3][1:])  # Extract the number after P.
        
        feature_data = sio.loadmat(feature_file)['tensor']
        features_512_map.append(feature_data)
        true_labels.append(true_label)
        pred_labels.append(pred_label)
    
    features_512_map = np.array(features_512_map)
    true_labels = np.array(true_labels)
    pred_labels = np.array(pred_labels)
    
    print(f"Weight matrix shape: {classifier_fc_params.shape}")
    print(f"Feature array shape: {features_512_map.shape}")
    print(f"True-label distribution: {np.bincount(true_labels)}")
    print(f"Predicted-label distribution: {np.bincount(pred_labels)}")
    
    return classifier_fc_params, features_512_map, true_labels, pred_labels

def softmax(x):
    """Compute softmax probabilities."""
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

def compute_hessian(classifier_fc_params, features_512_map, true_labels):
    """
    Compute feature importance from the Hessian diagonal of FC-layer weights.

    For one sample, the Hessian diagonal entry for weight W[k, j] is:
        d^2 L / d W[k, j]^2 = p[k] * (1 - p[k]) * x[j]^2

    The per-weight importance is then computed using the paper's score
    s_q = 1/2 * H_qq * w_q^2 and summed across all classes in each feature
    column. To preserve the existing function I/O, the return value remains
    an (M, M) matrix with aggregated feature importance on its diagonal.

    Note: the return value is a feature-importance matrix, not the full
    parameter Hessian.
    """
    num_classes, num_features = classifier_fc_params.shape
    hessian_diagonal = np.zeros_like(classifier_fc_params, dtype=np.float64)
    num_samples = len(features_512_map)

    if num_samples == 0:
        raise ValueError("features_512_map is empty; cannot compute the Hessian")
    
    for i in range(num_samples):
        feature = features_512_map[i].squeeze()  # (512,)

        if feature.shape != (num_features,):
            raise ValueError(
                f"Feature {i} has shape {feature.shape}; "
                f"expected ({num_features},)"
            )
        
        # Forward pass.
        logits = np.dot(classifier_fc_params, feature)  # (K,)
        probabilities = softmax(logits)

        # Exact Hessian diagonal of softmax cross-entropy with respect to
        # each weight W[k, j]. Labels affect the first derivative, while the
        # second derivative depends only on probabilities and input features.
        class_curvature = probabilities * (1.0 - probabilities)  # (K,)
        feature_square = feature ** 2  # (M,)
        hessian_diagonal += np.outer(class_curvature, feature_square)
    
    # Average over samples.
    hessian_diagonal /= num_samples

    weight_importance = 0.5 * hessian_diagonal * (classifier_fc_params ** 2)
    feature_importance = np.sum(weight_importance, axis=0)
    feature_importance_matrix = np.diag(feature_importance)
    return feature_importance_matrix

def compute_hessian_mse(classifier_fc_params, features_512_map, true_labels):
    """
    Compute feature importance from the Hessian diagonal of 1/2 MSE loss.

    For a linear fully connected layer, each class has:
        d^2 L / d W[k, j]^2 = x[j]^2

    To preserve the existing function I/O, this function returns an (M, M)
    feature-importance matrix with the paper's column-wise aggregated scores
    on its diagonal.
    """
    num_classes, num_features = classifier_fc_params.shape
    hessian_diagonal = np.zeros_like(classifier_fc_params, dtype=np.float64)
    num_samples = len(features_512_map)

    if num_samples == 0:
        raise ValueError("features_512_map is empty; cannot compute the Hessian")
    
    for i in range(num_samples):
        feature = features_512_map[i].squeeze()  # (512,)

        if feature.shape != (num_features,):
            raise ValueError(
                f"Feature {i} has shape {feature.shape}; "
                f"expected ({num_features},)"
            )

        hessian_diagonal += np.broadcast_to(
            feature ** 2, (num_classes, num_features)
        )
    
    hessian_diagonal /= num_samples
    weight_importance = 0.5 * hessian_diagonal * (classifier_fc_params ** 2)
    feature_importance = np.sum(weight_importance, axis=0)
    feature_importance_matrix = np.diag(feature_importance)
    return feature_importance_matrix

def prune_features(hessian_matrix, features_512_map, classifier_fc_params, pruning_percentage=0.3):
    """
    Structurally prune feature columns using the paper's Hessian importance.

    Per-weight importance:
        s_q = 1/2 * H_qq * w_q^2

    One feature dimension corresponds to one complete column of the weight
    matrix. Weight importance is therefore summed across all classes to
    obtain the final importance of each feature dimension.

    The hessian_matrix parameter name is retained for compatibility with
    existing calls. Its actual content is the diagonal feature-importance
    matrix returned by compute_hessian.
    """
    feature_importance_matrix = hessian_matrix
    num_features = classifier_fc_params.shape[1]
    if feature_importance_matrix.shape != (num_features, num_features):
        raise ValueError(
            f"Feature-importance matrix shape "
            f"{feature_importance_matrix.shape} is incompatible with "
            f"feature dimension {num_features}"
        )

    if not 0.0 <= pruning_percentage <= 1.0:
        raise ValueError("pruning_percentage must be in the range [0, 1]")

    # The diagonal contains feature importance aggregated using the paper's
    # Hessian pruning score.
    importance = np.diag(feature_importance_matrix)
    
    num_features = importance.shape[0]
    num_to_prune = int(num_features * pruning_percentage)
    
    # Retain feature indices with the highest importance.
    sorted_indices = np.argsort(importance)[::-1]  # Descending order.
    keep_indices = sorted_indices[:num_features - num_to_prune]
    prune_indices = sorted_indices[num_features - num_to_prune:]
    
    # Prune feature dimensions.
    pruned_features = []
    for feature in features_512_map:
        pruned_feature = feature[:, keep_indices]  # Retain important columns.
        pruned_features.append(pruned_feature)
    
    pruned_features = np.array(pruned_features)
    
    # Prune the corresponding weight columns.
    pruned_weights = classifier_fc_params[:, keep_indices]
    
    return pruned_features, pruned_weights, prune_indices, keep_indices

def evaluate_pruning_effect(features_512_map, pruned_features, classifier_fc_params, pruned_weights, true_labels):
    """
    Evaluate classification accuracy before and after pruning.
    """
    # Accuracy before pruning.
    correct_before = 0
    for i in range(len(features_512_map)):
        feature = features_512_map[i].squeeze()
        true_label = true_labels[i]
        logits = np.dot(classifier_fc_params, feature)
        pred_label = np.argmax(logits)
        if pred_label == true_label:
            correct_before += 1
    
    # Accuracy after pruning using the pruned weights.
    correct_after = 0
    for i in range(len(pruned_features)):
        feature = pruned_features[i].squeeze()
        true_label = true_labels[i]
        logits = np.dot(pruned_weights, feature)
        pred_label = np.argmax(logits)
        if pred_label == true_label:
            correct_after += 1
    
    accuracy_before = correct_before / len(features_512_map)
    accuracy_after = correct_after / len(pruned_features)
    
    print(f"Accuracy before pruning: {accuracy_before:.4f}")
    print(f"Accuracy after pruning: {accuracy_after:.4f}")
    print(f"Accuracy change: {accuracy_after - accuracy_before:+.4f}")
    
    return accuracy_before, accuracy_after

def main():
    datasets = ["MNIST", "FSDD", "CIFAR-10"]
    pruning_percentage = 0.6  # Fraction of feature columns to prune.
    for dataset in datasets:
        print(f"Processing dataset: {dataset}")
        print("=" * 50)
        
        try:
            # Load data.
            classifier_fc_params, features_512_map, true_labels, pred_labels = load_data_with_labels(dataset)
            
            # Compute feature importance from the cross-entropy Hessian
            # diagonal.
            print("Computing Hessian-based feature importance...")
            feature_importance_matrix = compute_hessian(
                classifier_fc_params, features_512_map, true_labels
            )
            
            # Prune feature dimensions and corresponding weight columns.
            print("Pruning feature dimensions...")
            pruned_features, pruned_weights, prune_indices, keep_indices = prune_features(
                feature_importance_matrix,
                features_512_map,
                classifier_fc_params,
                pruning_percentage=pruning_percentage
            )
            
            # Print pruning statistics.
            print(f"Original feature shape: {features_512_map.shape}")
            print(f"Pruned feature shape: {pruned_features.shape}")
            print(f"Original weight shape: {classifier_fc_params.shape}")
            print(f"Pruned weight shape: {pruned_weights.shape}")
            print(f"Pruned features: {len(prune_indices)}")
            print(f"Retained features: {len(keep_indices)}")
            
            # Evaluate the pruning result.
            print("\nPruning evaluation:")
            accuracy_before, accuracy_after = evaluate_pruning_effect(
                features_512_map, pruned_features, classifier_fc_params, pruned_weights, true_labels
            )
            
            # Collect all output data in one MAT-file-compatible dictionary.
            results = {
                # Original data.
                'original_features': features_512_map,
                'original_weights': classifier_fc_params,
                'true_labels': true_labels,
                'pred_labels': pred_labels,
                
                # Pruning results.
                'pruned_features': pruned_features,
                'pruned_weights': pruned_weights,
                'prune_indices': prune_indices,
                'keep_indices': keep_indices,
                
                # Retain the hessian_matrix field name for I/O compatibility.
                # It stores the diagonal feature-importance matrix computed
                # from Hessian diagonal entries.
                'hessian_matrix': feature_importance_matrix,
                'feature_importance': np.diag(feature_importance_matrix),
                
                # Evaluation results.
                'accuracy_before': accuracy_before,
                'accuracy_after': accuracy_after,
                'accuracy_change': accuracy_after - accuracy_before,
                
                # Metadata.
                'pruning_percentage': pruning_percentage,
                'dataset_name': dataset,
                'original_feature_shape': features_512_map.shape,
                'pruned_feature_shape': pruned_features.shape
            }
            
            # Save all results to one MAT file.
            os.makedirs(dataset, exist_ok=True)
            output_filename = f"{dataset}/pruning_results{pruning_percentage}.mat"
            sio.savemat(output_filename, results)
            
            print(f"\nAll results saved to: {output_filename}")
            print("Saved variables:")
            for key in results.keys():
                if isinstance(results[key], np.ndarray):
                    print(f"  {key}: {results[key].shape} {results[key].dtype}")
                else:
                    print(f"  {key}: {type(results[key]).__name__} = {results[key]}")
            
        except Exception as e:
            print(f"Error while processing dataset {dataset}: {e}")
            import traceback
            traceback.print_exc()
            continue
        
        print("\n")

if __name__ == "__main__":
    main()
