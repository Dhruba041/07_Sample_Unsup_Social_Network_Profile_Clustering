def kmeans_npca(predict):
    if predict == 0:
        return "Cluster 0: Outliers."
    elif predict == 1:
        return "Cluster 1: Socially Active with interest in Sports, Entertainment, and Fashion."
    elif predict == 2:
        return "Cluster 2: Not Active Socially."
    elif predict == 3:
        return "Cluster 3: Less Socially Active with interest in Sports, Entertainment, and Fashion."
    elif predict == 4:
        return "Cluster 4: Religious and Trendsetters and highly socially active."
    elif predict == 5:
        return "Cluster 5: Socially Active with high Fashion Sense."
    elif predict == 6:
        return "Cluster 6: Highly Socially Active with interest in Sports, Entertainment, and Fashion."
    elif predict == 7:
        return "Cluster 7: Less Socially Active with few Friends."
    elif predict == 8:
        return "Cluster 8: Socially Active with interest in Fashion."
    elif predict == 9:
        return "Cluster 9: Moderately Socially Active with Interest in all Fields."
    elif predict == 10:
        return "Cluster 10: Lives Riskily but highly Religious."
    elif predict == 11:
        return "Cluster 11: Less Socially Active with Average Friend Circle."
    else:
        return "Not Social."
    
def dbscan_npca(predict):
    if predict == 0:
        return "Cluster 0: Less Socially Active with few Friends."
    elif predict == 1:
        return "Cluster 1: Socially Active with Interests in Everything."
    elif predict == 2:
        return "Cluster 2: Socially Active with Interest in Entertaintment."
    elif predict == 3:
        return "Cluster 3: Inactive."
    elif predict == 4:
        return "Cluster 4: Socially Active with Interest in Religion."
    elif predict == 5:
        return "Cluster 5: Socially Active with Interests in Sports and Entertainment."
    else:
        return "Outiers."
