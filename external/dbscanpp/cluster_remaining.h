using namespace std;

void cluster_remaining_cy(int n,
                          int * closest_point,
                          int * result) {

    for (int i = 0; i < n; i++) {
        if (result[i] < 0) {
            result[i] = result[closest_point[i]];
        }
    }
}
