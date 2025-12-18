from sklearn.base import BaseEstimator, TransformerMixin

class WeightAdjuster(BaseEstimator, TransformerMixin):
    def __init__(self, feature_lengths, color_weight=None, edge_weight=None, texture_weight=None):
        self.feature_lengths = feature_lengths
        self.color_weight = color_weight
        self.edge_weight = edge_weight
        self.texture_weight = texture_weight

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_weighted = X.copy()
        color_len = self.feature_lengths["color"]
        edge_len = self.feature_lengths["edge"]
        texture_len = self.feature_lengths["texture"]
        total_len = color_len + edge_len + texture_len

        # Balanced contributions as fallback
        c_w = self.color_weight if self.color_weight is not None else (total_len / color_len)
        e_w = self.edge_weight if self.edge_weight is not None else (total_len / edge_len)
        t_w = self.texture_weight if self.texture_weight is not None else (total_len / texture_len)

        X_weighted[:, :color_len] *= c_w

        edge_end = color_len + edge_len
        X_weighted[:, color_len : edge_end] *= e_w    

        X_weighted[:, -texture_len:] *= t_w
        
        return X_weighted