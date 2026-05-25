"""Configuration parameters for the RL-based recommendation optimization system."""

# Environment Configuration
EMBEDDING_DIM = 16  # Dimension of content/user embedding space
NUM_USER_GROUPS = 18  # G: number of user groups
NUM_CREATORS = 50  # N: number of creators
NUM_EPOCHS = 100  # Total training epochs

# Creator Local-Search Configuration
LOCAL_SEARCH_STEPS = 10  # K: steps per epoch for creators to reach local equilibrium
PERTURBATION_STDDEV = 0.1  # σ_ε: standard deviation for random perturbation samples

# RL Training Configuration
LEARNING_RATE = 3e-4  # Actor and critic learning rate
PPO_EPOCHS = 4  # Number of PPO optimization epochs per training step
PPO_CLIP_RATIO = 0.2  # Clipping parameter for PPO objective
BATCH_SIZE = 64  # Batch size for gradient updates
GAMMA = 0.99  # Discount factor
GAE_LAMBDA = 0.95  # Generalized Advantage Estimation lambda
ENTROPY_COEFF = 0.01  # Entropy coefficient for exploration

# Reward Configuration
FAIRNESS_LAMBDA = 0.1  # λ: weight for fairness penalty in R2 and R3
VIABILITY_THRESHOLD = 0.0  # τ: minimum utility for creator survival (stretch extension)

# Evaluation Configuration
NUM_EVAL_ENVS = 3  # Number of diverse environment families for evaluation
EVAL_EPISODES_PER_ENV = 5  # Episodes to evaluate per environment family
HETEROGENEOUS_CREATOR_MIX = {
    "local_search": 0.6,  # Proportion of original local-search creators
    "gradient_following": 0.25,  # Gradient-based optimizers
    "noisy": 0.15  # Weakly optimizing creators
}

# Neural Network Architecture
ACTOR_HIDDEN_DIMS = [256, 256]  # Hidden layer dimensions for actor network
CRITIC_HIDDEN_DIMS = [256, 256]  # Hidden layer dimensions for critic network

# State Space Features
STATE_FEATURES = {
    "use_weight_vector": True,
    "use_group_utilities": True,
    "use_group_sizes": True,
    "use_creator_histogram": True,  # Alternative: K-means centroids
    "histogram_bins": 8,
}

# Baseline Configuration (closed-form rule from Yao et al.)
BASELINE_LEARNING_RATE = 0.1  # Hand-tuned learning rate for multiplicative update
BASELINE_CLIP_BOUNDS = (0.01, 10.0)  # Min/max clips for weight adjustments
