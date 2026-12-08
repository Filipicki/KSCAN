#include <queue>

using namespace std;

void DBSCAN_cy(int c, int n,
               int * X_core,
               int * neighbors,
               int * num_neighbors,
               int * result) {

    queue<int> q = queue<int>();
    int neighbor, start_ind, end_ind, point, cnt = 0;

    for (int i = 0; i < c; i++) {
        q = queue<int>();
        if (result[X_core[i]] == -1) {
            q.push(i);

            while (!q.empty()) {
                point = q.front();
                q.pop();

                start_ind = 0;
                if (point != 0) {
                    start_ind = num_neighbors[point - 1];
                }
                end_ind = num_neighbors[point];

                for (int j = start_ind; j < end_ind; j++) {
                    neighbor = neighbors[j];
                    if (result[X_core[neighbor]] == -1) {
                        q.push(neighbor);
                        result[X_core[neighbor]] = cnt;
                    }
                }
            }

            cnt ++;
        }
    }
}
