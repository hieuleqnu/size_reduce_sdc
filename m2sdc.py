# -*- coding: utf-8 -*-
# This code SDC two Hermitian matrices A and B.
#   It follows from Algorithm 1 in the manuscript jlFac
# DETAIL:
#   + If A and B are NOT SDC then V = O; state <= 0.
#   + Else, V simultaneously diagonalize A and B; and state >=1.
# m2nsdc
# INPUT:
# ^^^^^
#  + option == "real": A, B are both real
#  + option == "complex": one of A, B is complex   
"""
Created on Tue Mar 31 16:47:56 2026

@author: Thanh Hieu LE@MQNU
"""

import numpy as np
from scipy import linalg

def sorterm(P, D):
    """Sắp xếp giá trị riêng và vector riêng theo thứ tự giảm dần"""
    idx = np.argsort(D)[::-1]
    return P[:, idx], D[idx]

def sortzero(P, D, tol):
    """Sắp xếp các giá trị khác 0 lên trước, các giá trị bằng 0 ra sau"""
    """% sort non-zero then zero"""    
    abs_D = np.abs(D)
    idx_nonzero = np.where(abs_D >= tol)[0]
    idx_zero = np.where(abs_D < tol)[0]
    new_idx = np.concatenate((idx_nonzero, idx_zero))
    return P[:, new_idx], D[new_idx]

def m2nsdc(AA_diag, BB, toll):
    """SDC hai ma trận khi AA là ma trận đường chéo (đầu vào dạng vector)"""
    l = len(AA_diag)
    
    # Tính inv(diag(AA)) * BB
    # Tương đương diag(1./AA) @ BB
    invAA_BB = np.diag(1.0 / AA_diag) @ BB
    
    # Giải bài toán giá trị riêng tiêu chuẩn
    J, PP = linalg.eig(invAA_BB)
    
    if np.max(np.abs(np.imag(J))) > toll:
        print("---------CASE 1-----------")
        return np.zeros((l, l)), None, -1
    
    J = np.real(J)
    PP = np.real(PP)
    st = 1
    
    # Sắp xếp
    PP, J = sorterm(PP, J)
    
    # Xử lý các giá trị riêng lặp (uniquetol tương đương)
    uni = np.unique(np.round(J / (toll * np.max(np.abs(J)) + 1e-15)) * (toll * np.max(np.abs(J)) + 1e-15))
    
    # Tính lại AA trong không gian mới
    AA_new = PP.T @ np.diag(AA_diag) @ PP
    
    for val in uni:
        I = np.where(np.abs(J - val) <= toll * np.max(np.abs(J)))[0]
        if len(I) > 1:
            idx_start, idx_end = np.min(I), np.max(I) + 1
            # Eig cho khối ma trận con
            _, Pi = linalg.eigh(AA_new[idx_start:idx_end, idx_start:idx_end])
            PP[:, idx_start:idx_end] = PP[:, idx_start:idx_end] @ Pi
            
    return PP, J, st

def m2sdc(A, B):
    """
    Simultaneous Diagonalization of two Hermitian matrices A and B.
    Chuyển đổi từ thuật toán m2sdc.m (Matlab)
    """
    n = A.shape[0]
    tol = n * np.spacing(linalg.norm(A))
    
    # Chéo hóa A trước
    A1_vals, V = linalg.eigh(A)
    # Sắp xếp các giá trị gần 0 ra sau
    V, A1_vals = sortzero(V, A1_vals, tol)
    
    r = np.sum(np.abs(A1_vals) > tol)
    B_trans = V.T @ B @ V
    
    # CASE 1: A là ma trận đủ hạng (full rank)
    if r == n:
        P, J, state = m2nsdc(A1_vals, B_trans, tol)
        if state == -1:
            return np.zeros((n, n)), None, None, -11
        elif state == -2:
            return np.zeros((n, n)), None, None, -12
        else:
            V = V @ P
            return V, None, J, 1

    # CASE 2: A suy biến (r < n)
    B3 = B_trans[r:, r:]
    B2 = B_trans[:r, r:]
    pB3 = linalg.pinv(B3)
    
    # Kiểm tra điều kiện tương thích
    if linalg.norm(B3 @ pB3 @ B2.T - B2.T) > tol:
        return np.zeros((n, n)), None, None, -21
    else:
        X = -pB3 @ B2.T
        # Cập nhật V: V[:, :r] = V[:, :r] + V[:, r:] @ X
        V[:, :r] = V[:, :r] + V[:, r:] @ X
        
        # pB3_new = B_trans[:r, :r] + B2 @ X
        pB3_new = B_trans[:r, :r] + B2 @ X
        
        print("=====m2nsdc, the second time =====")
        P, J, state_ns = m2nsdc(A1_vals[:r], pB3_new, tol)
        
        if state_ns < 0:
            state = -211 if state_ns == -1 else -212
            return np.zeros((n, n)), None, None, state
        else:
            V[:, :r] = V[:, :r] @ P
            # Chéo hóa khối B3 còn lại
            _, V1 = linalg.eigh(B3)
            V[:, r:] = V[:, r:] @ V1
            return V, X, J, 2

# Ví dụ sử dụng:
# A = np.array([[2, 1], [1, 2]])
# B = np.array([[1, 0], [0, 1]])
# V, X, J, state = m2sdc(A, B)

###TEST####
# Giả sử hàm m2sdc đã được định nghĩa ở trên hoặc được import từ module khác
# from your_module import m2sdc

def test_sdc():
    # 1. Các ma trận mẫu (theo khai báo trong file test.m)
    B_sample = np.array([
        [1, 0, 0, 1],
        [0, 1, 1, 0],
        [0, 1, 5, 0],
        [1, 0, 0, 1]
    ])

    A_sample = np.array([
        [1, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 4]
    ])

    # 2. Nhập bậc của ma trận từ người dùng
    try:
        n = int(input('Order of matrices = '))
    except ValueError:
        print("Vui lòng nhập một số nguyên.")
        return

    # 3. Tạo dữ liệu thử nghiệm ngẫu nhiên
    # Q = rand(n)
    Q = np.random.rand(n, n)

    # Tạo ma trận đối xứng A và B bằng cách mô phỏng phân tích giá trị riêng
    # A = Q' * diag(rand(n,1)) * Q
    diag_A = np.diag(np.random.rand(n))
    diag_B = np.diag(np.random.rand(n))

    A = Q.T @ diag_A @ Q
    B = Q.T @ diag_B @ Q

    # 4. Thực hiện chéo hóa đồng thời bằng hàm m2sdc
    # [V, X, J, state] = m2sdc(A, B)
    V, X, J, state = m2sdc(A, B)

    print(f"\nKết thúc thuật toán. State: {state}")

    # 5. Kiểm tra kết quả (Độ lệch so với ma trận đường chéo)
    if V is not None and not np.all(V == 0):
        # Tính V'*A*V và V'*B*V
        VAV = V.T @ A @ V
        VBV = V.T @ B @ V

        # Tính norm của phần ngoài đường chéo (off-diagonal)
        # norm(M - diag(diag(M)))
        off_diag_A = linalg.norm(VAV - np.diag(np.diag(VAV)))
        off_diag_B = linalg.norm(VBV - np.diag(np.diag(VBV)))

        print("\nSai số chéo hóa (Off-diagonal norm):")
        print(f"Norm A: {off_diag_A:.15e}")
        print(f"Norm B: {off_diag_B:.15e}")
        
        # In kết quả tương tự định dạng [normA normB] trong Matlab
        print(f"\nnormA_normB = [{off_diag_A:.15e}  {off_diag_B:.15e}]")
    else:
        print("Không tìm thấy ma trận V thỏa mãn (V là ma trận không).")

if __name__ == "__main__":
    test_sdc()
