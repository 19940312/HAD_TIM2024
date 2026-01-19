import torch.nn as nn
import torch
from typing import Tuple, Dict, Optional, List
import time
import numpy as np

class DLRSPs_DAEs(nn.Module):
    """
    The DLRSPs-DAEs model corresponding to the paper termed as "Dynamic Low-Rank and Sparse Priors Constrained Deep Autoencoders for Hyperspectral Anomaly Detection".
    """

    def __init__(self, b: int, nH: int = 20):
        """
        Initialize the DLRSPs-DAEs model

        Parameters:
        b: Number of spectral bands in the hyperspectral image
        nH: Number of latent layer nodes
        """
        super(DLRSPs_DAEs, self).__init__()

        self.b = b
        self.nH = nH

        # Shared Encoder
        # Structure: b -> floor(b/2) -> floor(b/4) -> nH
        self.encoder_fc1 = nn.Linear(b, b // 2)
        self.encoder_bn1 = nn.BatchNorm1d(b // 2)

        self.encoder_fc2 = nn.Linear(b // 2, b // 4)
        self.encoder_bn2 = nn.BatchNorm1d(b // 4)

        self.encoder_fc3 = nn.Linear(b // 4, nH)
        self.encoder_bn3 = nn.BatchNorm1d(nH)

        # Decoder_LR
        self.decoder_LR_fc1 = nn.Linear(nH, b // 4)
        self.decoder_LR_bn1 = nn.BatchNorm1d(b // 4)

        self.decoder_LR_fc2 = nn.Linear(b // 4, b // 2)
        self.decoder_LR_bn2 = nn.BatchNorm1d(b // 2)

        self.decoder_LR_fc3 = nn.Linear(b // 2, b)

        # Decoder_S
        self.decoder_S_fc1 = nn.Linear(nH, b // 4)
        self.decoder_S_bn1 = nn.BatchNorm1d(b // 4)

        self.decoder_S_fc2 = nn.Linear(b // 4, b // 2)
        self.decoder_S_bn2 = nn.BatchNorm1d(b // 2)

        self.decoder_S_fc3 = nn.Linear(b // 2, b)

        # activation function
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def encode(self, X: torch.Tensor) -> torch.Tensor:
        """Encoding process"""
        x = self.encoder_fc1(X)
        x = self.encoder_bn1(x)
        x = self.relu(x)

        x = self.encoder_fc2(x)
        x = self.encoder_bn2(x)
        x = self.relu(x)

        x = self.encoder_fc3(x)
        x = self.encoder_bn3(x)
        z = self.relu(x)

        return z

    def decode_LR(self, z: torch.Tensor) -> torch.Tensor:
        """Low-rank component decoding"""
        x = self.decoder_LR_fc1(z)
        x = self.decoder_LR_bn1(x)
        x = self.relu(x)

        x = self.decoder_LR_fc2(x)
        x = self.decoder_LR_bn2(x)
        x = self.relu(x)

        x = self.decoder_LR_fc3(x)
        x = self.sigmoid(x)

        return x

    def decode_S(self, z: torch.Tensor) -> torch.Tensor:
        """Sparse component decoding"""
        x = self.decoder_S_fc1(z)
        x = self.decoder_S_bn1(x)
        x = self.relu(x)

        x = self.decoder_S_fc2(x)
        x = self.decoder_S_bn2(x)
        x = self.relu(x)

        x = self.decoder_S_fc3(x)
        x = self.sigmoid(x)

        return x

    def forward(self, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward propagation

        Parameter:
        X: input hyperspectral data [N, b]

        返回:
        X_LR_recon: Reconstructed low-rank component [N, b]
        X_S_recon: Reconstructed sparse component [N, b]
        """
        # Encoding
        z = self.encode(X)

        # Decoding
        X_LR_recon = self.decode_LR(z)
        X_S_recon = self.decode_S(z)

        return X_LR_recon, X_S_recon

    def nuclear_norm(self, L: torch.Tensor) -> torch.Tensor:
        """Calculate the nuclear norm of the matrix (low-rank constraint)"""
        return torch.sum(torch.linalg.svdvals(L))

    def l1_norm(self, S: torch.Tensor) -> torch.Tensor:
        """Calculate the L1 norm of the matrix (sparse constraint)"""
        return torch.sum(torch.abs(S))

    def l21_norm(self, E: torch.Tensor) -> torch.Tensor:
        """Calculate the L2,1 norm of the matrix (noise constraint)"""
        return torch.sum(torch.sqrt(torch.sum(E ** 2, dim=1) + 1e-8))


class DLRSPs_DAEs_Detector:
    """
    Complete implementation of DLRSPs-DAEs detector
    Includes end-to-end joint optimization and anomaly detection
    """

    def __init__(self,
                 b: int,
                 nH: int = 20,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize detector

        Parameters:
        b: Number of spectral bands
        nH: Number of latent layer nodes
        device: Computing device
        """
        self.device = device
        self.b = b
        self.nH = nH

        # Initialize model
        self.model = DLRSPs_DAEs(b, nH).to(device)

        # Optimization parameter defaults
        self.lambda_val = 1
        self.beta_val = 0.1
        self.gamma_val = 0.01
        self.alpha_val = 0.1
        self.nu_val = 0.1

        # Optimization process parameters
        self.mu = 1e-4
        self.mu_max = 1e10
        self.rho = 1.1
        self.iter_max = 600

        # Nonlinear fusion parameters
        self.k = 2.0

        # Store intermediate results
        self.L_final = None
        self.S_final = None
        self.E_final = None

    def set_parameters(self,
                       lambda_val: float = None,
                       beta_val: float = None,
                       gamma_val: float = None,
                       alpha_val: float = None,
                       nu_val: float = None,
                       k: float = None):
        """Set model parameters"""
        if lambda_val is not None:
            self.lambda_val = lambda_val
        if beta_val is not None:
            self.beta_val = beta_val
        if gamma_val is not None:
            self.gamma_val = gamma_val
        if alpha_val is not None:
            self.alpha_val = alpha_val
        if nu_val is not None:
            self.nu_val = nu_val
        if k is not None:
            self.k = k

    def _singular_value_thresholding(self, X: torch.Tensor, tau: float) -> torch.Tensor:
        """
        Singular value thresholding operation (corresponding to the Ψ operation in the paper)
        """
        # For large matrices, use randomized SVD for improved efficiency
        if X.shape[0] > 10000 or X.shape[1] > 500:
            # Use randomized SVD approximation
            U, S, V = torch.svd_lowrank(X, q=min(50, min(X.shape)))
        else:
            U, S, V = torch.svd(X)

        S_thresholded = torch.clamp(S - tau, min=0)
        if len(S_thresholded.shape) == 1:
            S_thresholded = torch.diag(S_thresholded)

        return U @ S_thresholded @ V.t()

    def _soft_thresholding(self, X: torch.Tensor, tau: float) -> torch.Tensor:
        """
        Soft thresholding operation (corresponding to the Φ operation in the paper)
        """
        return torch.sign(X) * torch.clamp(torch.abs(X) - tau, min=0)

    def _l21_thresholding(self, X: torch.Tensor, tau: float) -> torch.Tensor:
        """
        L2,1 norm thresholding operation (corresponding to the Γ operation in the paper)
        """
        row_norms = torch.norm(X, dim=1, keepdim=True)
        scale = torch.clamp(1 - tau / (row_norms + 1e-8), min=0)
        return X * scale

    def _compute_dae_loss(self, L: torch.Tensor, S: torch.Tensor,
                          P: torch.Tensor, Q: torch.Tensor,
                          batch_size: int) -> torch.Tensor:
        """Calculate DAE loss"""
        loss_L = torch.norm(L - P, 'fro') ** 2 / batch_size
        loss_S = torch.norm(S - Q, 'fro') ** 2 / batch_size
        return self.alpha_val * loss_L + self.nu_val * loss_S

    def _compute_total_loss(self, L: torch.Tensor, S: torch.Tensor, E: torch.Tensor,
                            Y: torch.Tensor, X: torch.Tensor, mu: float) -> torch.Tensor:
        """Calculate total loss"""
        # Low-rank, sparse, noise constraints
        reg_loss = (self.lambda_val * self.model.nuclear_norm(L) +
                    self.beta_val * self.model.l1_norm(S) +
                    self.gamma_val * self.model.l21_norm(E))

        # Lagrangian term and penalty term
        constraint = X - L - S - E
        aug_lag = torch.trace(Y.t() @ constraint) + mu / 2 * torch.norm(constraint, 'fro') ** 2

        return reg_loss + aug_lag

    def admm_optimization(self, X: torch.Tensor,
                          learning_rate: float = 1e-3) -> Dict:
        """
        ADMM optimization algorithm

        Parameters:
        X: input hyperspectral data [N, b]
        learning_rate: learning rate

        return:
        the dict containing optimization results
        """
        N = X.shape[0]
        X = X.to(self.device)

        # Initialize variables
        L = torch.zeros_like(X)
        S = torch.zeros_like(X)
        E = torch.zeros_like(X)
        Y = torch.zeros_like(X)

        mu = self.mu
        mu_max = self.mu_max
        rho = self.rho

        # Create optimizer
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

        # Store intermediate results
        results = {
            'L_list': [],
            'S_list': [],
            'losses': [],
            'dae_losses': []
        }

        print(f"Starting ADMM optimization with {self.iter_max} iterations...")

        # Iterative optimization
        for iter in range(self.iter_max):
            # Set current variables to not require gradients (except for DAE parameters)
            L = L.detach().requires_grad_(False)
            S = S.detach().requires_grad_(False)
            E = E.detach().requires_grad_(False)
            Y = Y.detach().requires_grad_(False)

            # Obtain the output of the current model (gradients required for DAE training)
            P, Q = self.model(X)  # P = f^LR_de(f_en(X)), Q = f^S_de(f_en(X))

            # 1. Update L (low-rank component)
            with torch.no_grad():
                numerator_L = 2 * self.alpha_val * P.detach() + mu * (X - S - E) + Y
                denominator_L = 2 * self.alpha_val + mu
                L_new = self._singular_value_thresholding(numerator_L / denominator_L,
                                                          self.lambda_val / denominator_L)
                L = L_new

            # 2. Update S (sparse component)
            with torch.no_grad():
                numerator_S = 2 * self.nu_val * Q.detach() + mu * (X - L - E) + Y
                denominator_S = 2 * self.nu_val + mu
                S_new = self._soft_thresholding(numerator_S / denominator_S,
                                                self.beta_val / denominator_S)
                S = S_new

            # 3. Update E (noise component)
            with torch.no_grad():
                E_input = X - L - S + Y / mu
                E_new = self._l21_thresholding(E_input, self.gamma_val / mu)
                E = E_new

            # 4. Update Y (Lagrange multiplier)
            with torch.no_grad():
                Y = Y + mu * (X - L - S - E)

            # 5. Update penalty parameter μ
            with torch.no_grad():
                mu = min(rho * mu, mu_max)

            # 6. Update DAE parameters
            optimizer.zero_grad()

            # Recalculate P, Q
            P_new, Q_new = self.model(X)

            # Calculate DAE loss
            loss_dae = self._compute_dae_loss(L.detach(), S.detach(), P_new, Q_new, N)

            # Backpropagation
            loss_dae.backward()
            optimizer.step()

            # Calculate total loss
            with torch.no_grad():
                total_loss = self._compute_total_loss(L, S, E, Y, X, mu)
                results['losses'].append(total_loss.item())
                results['dae_losses'].append(loss_dae.item())

            # Store results (save every 20 iterations)
            if (iter + 1) % 20 == 0 or iter == 0:
                with torch.no_grad():
                    results['L_list'].append(L.cpu().clone())
                    results['S_list'].append(S.cpu().clone())

            # Print progress
            if (iter + 1) % 50 == 0 or iter == 0:
                print(f'Iteration {iter + 1}/{self.iter_max}, '
                      f'Total Loss: {total_loss.item():.6f}, '
                      f'DAE Loss: {loss_dae.item():.6f}')

        # 保存最终结果
        self.L_final = L.detach().cpu()
        self.S_final = S.detach().cpu()
        self.E_final = E.detach().cpu()

        print(f"ADMM optimization completed. Final loss: {total_loss.item():.6f}")

        return results

    def compute_RX_detector(self, X: torch.Tensor) -> torch.Tensor:
        """
        Calculate the RX detector response

        parameter:
        X: input data [N, b]

        return:
        R: RX detection result [N]
        """
        X = X.to(self.device)

        # Calculate the mean
        mean = torch.mean(X, dim=0, keepdim=True)

        # Center the data
        X_centered = X - mean

        # Calculate the covariance matrix
        cov = torch.cov(X.t())

        # Add regularization term to avoid singular matrix
        cov = cov + torch.eye(self.b).to(self.device) * 1e-6

        # Calculate the inverse covariance matrix
        try:
            inv_cov = torch.linalg.inv(cov)
        except:
            # If the matrix is singular, use the pseudoinverse
            inv_cov = torch.linalg.pinv(cov)

        # Calculate Mahalanobis distance (RX detector)
        # (x - μ)^T Σ^{-1} (x - μ)
        mahalanobis = torch.sum((X_centered @ inv_cov) * X_centered, dim=1)

        return mahalanobis

    def anomaly_detection(self, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Complete anomaly detection process

        Parameter:
        X: input hyperspectral data [N, b]

        return:
        R_final: final detection result [N]
        R_L: detection results based on the low-rank component [N]
        R_S: detection results based on the sparse component [N]
        """
        X = X.to(self.device)

        # Set the model to evaluation mode
        self.model.eval()

        with torch.no_grad():
            # 1. Obtain reconstructed data through the trained DAE
            X_LR_recon, X_S_recon = self.model(X)

            # 2. Calculate the residual based on the low-rank component
            residual = X - X_LR_recon
            R_L = self.compute_RX_detector(residual)

            # 3. Calculate the response based on the sparse component
            R_S = self.compute_RX_detector(X_S_recon)

            # 4. Nonlinear fusion
            R_final = R_L * (1 - torch.exp(-self.k * R_S))

        return R_final.cpu(), R_L.cpu(), R_S.cpu()

    def train(self,
              X_train: torch.Tensor,
              learning_rate: float = 1e-2,
              param_config: Dict = None) -> Dict:
        """
        Train the DLRSPs-DAEs detector

        Parameters:
        X_train: train data [N, b]
        learning_rate: learning rate
        param_config: parameter configuration dict

        return :
        Optimization results dict
        """
        # Setting parameters
        if param_config is not None:
            self.set_parameters(**param_config)

        print("Starting DLRSPs-DAEs training...")
        print(f"Input shape: {X_train.shape}")
        print(f"Parameters: λ={self.lambda_val}, β={self.beta_val}, γ={self.gamma_val}, "
              f"α={self.alpha_val}, ν={self.nu_val}, k={self.k}")
        print(f"Device: {self.device}")

        # Perform ADMM optimization
        start_time = time.time()
        results = self.admm_optimization(X_train, learning_rate)
        training_time = time.time() - start_time

        print(f"Training completed in {training_time:.2f} seconds")

        return results

    def evaluate(self,
                 X_test: torch.Tensor,
                 ground_truth: Optional[torch.Tensor] = None) -> Dict:
        """
        evaluate the performance of the detector

        Parameters:
        X_test: test data [N, b]
        ground_truth: true label [N]

        return:
        evaluation results dict
        """
        print("Evaluating detection performance...")

        # Perform anomaly detection
        R_final, R_L, R_S = self.anomaly_detection(X_test)

        results = {
            'R_final': R_final.numpy(),
            'R_L': R_L.numpy(),
            'R_S': R_S.numpy()
        }

        # If there are ground truth labels, calculate metrics such as AUC
        if ground_truth is not None:
            try:
                from sklearn.metrics import roc_auc_score, roc_curve

                # Ensure that ground_truth is a numpy array
                if torch.is_tensor(ground_truth):
                    ground_truth_np = ground_truth.cpu().numpy()
                else:
                    ground_truth_np = np.array(ground_truth)

                # 计算AUC
                auc_final = roc_auc_score(ground_truth_np, R_final.numpy())
                auc_L = roc_auc_score(ground_truth_np, R_L.numpy())
                auc_S = roc_auc_score(ground_truth_np, R_S.numpy())

                results['auc_final'] = auc_final
                results['auc_L'] = auc_L
                results['auc_S'] = auc_S

                print(f"Detection AUC - Final: {auc_final:.4f}, "
                      f"LR-based: {auc_L:.4f}, "
                      f"S-based: {auc_S:.4f}")

            except ImportError:
                print("scikit-learn not installed. Skipping AUC calculation.")
            except Exception as e:
                print(f"Error calculating AUC: {e}")

        return results

    def save_model(self, path: str):
        """Saving model"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'lambda_val': self.lambda_val,
            'beta_val': self.beta_val,
            'gamma_val': self.gamma_val,
            'alpha_val': self.alpha_val,
            'nu_val': self.nu_val,
            'k': self.k,
            'L_final': self.L_final,
            'S_final': self.S_final,
            'E_final': self.E_final
        }, path)
        print(f"Model saved to {path}")

    def load_model(self, path: str):
        """Loading model"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])

        self.lambda_val = checkpoint['lambda_val']
        self.beta_val = checkpoint['beta_val']
        self.gamma_val = checkpoint['gamma_val']
        self.alpha_val = checkpoint['alpha_val']
        self.nu_val = checkpoint['nu_val']
        self.k = checkpoint['k']

        self.L_final = checkpoint['L_final']
        self.S_final = checkpoint['S_final']
        self.E_final = checkpoint['E_final']

        print(f"Model loaded from {path}")