import torch
import numpy as np
import scipy.io as scio
import utils
import model

def main(data_path):
    """
    How to use the DLRSPs-DAEs detector
    """
    # Set random seed
    torch.manual_seed(6)
    np.random.seed(6)

    data = scio.loadmat('{}'.format(data_path))
    hsi2d, rows, cols, bands = utils.preprocess_hsi_data(data['data'], normalize=True)
    ground_truth = torch.tensor((data['map']).reshape(-1), dtype=torch.float32)

    # Create detector
    print("Initializing DLRSPs-DAEs detector...")
    detector = model.DLRSPs_DAEs_Detector(b=bands, nH=20)

    # Set parameters
    param_config = {
        'lambda_val': 0.001,  # λ
        'beta_val': 0.01,  # β
        'gamma_val': 0.01,  # γ
        'alpha_val': 0.1,  # α
        'nu_val': 0.01,  # ν
        'k': 9  # Transformation coefficients
    }

    # Train the detector
    print("\nTraining detector...")
    results = detector.train(hsi2d,
                             learning_rate=1e-4,
                             param_config=param_config)

    # Perform anomaly detection
    print("\nPerforming anomaly detection...")
    detection_results, R_L, R_S = detector.anomaly_detection(hsi2d)

    print(f"Detection results shape: {detection_results.shape}")
    print(f"Detection score - Min: {detection_results.min():.4f}, "
          f"Max: {detection_results.max():.4f}, "
          f"Mean: {detection_results.mean():.4f}")

    # Evaluate performance
    print("\nEvaluating performance...")
    eval_results = detector.evaluate(hsi2d, ground_truth)

    # Plot the loss curve (if available)
    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(12, 4))

        plt.subplot(1, 2, 1)
        plt.plot(results['losses'])
        plt.xlabel('Iteration')
        plt.ylabel('Total Loss')
        plt.title('Total Loss during ADMM Optimization')
        plt.grid(True)

        plt.subplot(1, 2, 2)
        plt.plot(results['dae_losses'])
        plt.xlabel('Iteration')
        plt.ylabel('DAE Loss')
        plt.title('DAE Loss during ADMM Optimization')
        plt.grid(True)

        plt.tight_layout()
        plt.savefig('optimization_losses.png')
        print("Loss curves saved to optimization_losses.png")

    except ImportError:
        print("matplotlib not installed. Skipping loss visualization.")

    return detector, results, eval_results

if __name__ == "__main__":

    data_path = "abu-airport-2.mat"
    detector, results, eval_results = main(data_path=data_path)

    # Save model
    detector.save_model('dlrsps_daes_model.pth')