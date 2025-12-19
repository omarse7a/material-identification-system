from sklearn.base import BaseEstimator, TransformerMixin

class WeightAdjuster(BaseEstimator, TransformerMixin):
    def __init__(self, feature_lengths, color_weight=None, edge_weight=None, texture_weight=None, extra_weight=None):
        self.feature_lengths = feature_lengths
        self.color_weight = color_weight
        self.edge_weight = edge_weight
        self.texture_weight = texture_weight
        self.extra_weight = extra_weight
        
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_weighted = X.copy()
        
        # Get lengths
        c_len = self.feature_lengths["color"]
        e_len = self.feature_lengths["edge"]
        t_len = self.feature_lengths["texture"]
        ex_len = self.feature_lengths.get("extra", 0)
        
        total_len = c_len + e_len + t_len + ex_len

        # Balanced contributions as fallback
        c_w = self.color_weight if self.color_weight is not None else (total_len / c_len)
        e_w = self.edge_weight  if self.edge_weight  is not None else (total_len / e_len)
        t_w = self.texture_weight if self.texture_weight is not None else (total_len / t_len)
        if ex_len > 0:
            ex_w = self.extra_weight if self.extra_weight is not None else (total_len / ex_len)
        else:
            ex_w = 0

        start = 0
        end = c_len
        X_weighted[:, start:end] *= c_w
        
        start = end
        end = start + e_len
        X_weighted[:, start:end] *= e_w    
        
        start = end
        end = start + t_len
        X_weighted[:, start:end] *= t_w
        
        if ex_len > 0:
            start = end
            X_weighted[:, start:] *= ex_w
        
        return X_weighted