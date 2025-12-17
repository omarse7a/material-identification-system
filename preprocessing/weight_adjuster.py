from sklearn.base import BaseEstimator, TransformerMixin


class WeightAdjuster(BaseEstimator, TransformerMixin):
    def __init__(self, feature_lengths, feature_weights=None):
        self.feature_lengths = feature_lengths
        self.feature_weights = feature_weights
        
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # Calculate weights if not provided
        if self.feature_weights is None:
            total_len = sum(self.feature_lengths.values())
            color_weight = total_len / self.feature_lengths["color"]
            edge_weight = total_len / self.feature_lengths["edge"]
            texture_weight = total_len / self.feature_lengths["texture"]
        else:
            color_weight = self.feature_weights.get("color", 1.0)
            edge_weight = self.feature_weights.get("edge", 1.0)
            texture_weight = self.feature_weights.get("texture", 1.0)
        
        X_weighted = X.copy()
        color_len = self.feature_lengths["color"]
        edge_len = self.feature_lengths["edge"]
        texture_len = self.feature_lengths["texture"]
        
        # Boost Color
        X_weighted[:, :color_len] *= color_weight
        # Boost Edge
        X_weighted[:, color_len:color_len + edge_len] *= edge_weight    
        # Boost Texture
        X_weighted[:, -texture_len:] *= texture_weight
        return X_weighted