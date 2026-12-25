#pragma once
#include <map>
#include <list>
#include <vector>
#include <algorithm>
#include <iostream>
class Sparse_Matrix
{
private:
	int row_sz;
	int col_sz;
	std::map<unsigned int ,std::map< unsigned int ,double > > data_Matrix;
	std::vector<unsigned int>global_count;
public:
	Sparse_Matrix(void);
	Sparse_Matrix(unsigned int row_size,unsigned int col_size);
	~Sparse_Matrix(void);
	void setValue(unsigned int rid, unsigned int cid, double value);
	void addValue(unsigned int rid, unsigned int cid, double value);
	bool addRow(unsigned int rid, std::vector<double>& right);
	bool addRow(unsigned int rid, std::map<unsigned int,double>& right);
	bool addColumn(unsigned int cid, std::vector<double>& right);
	double getValue(unsigned int rid, unsigned int cid);
	bool addTo(Sparse_Matrix& matrix);
	bool subtractFrom(Sparse_Matrix& matrix);
	bool multipleTo(std::vector<double>& right, std::vector<double>& left);
	bool multipleTo(int st_rowid, int ed_rowid, std::vector<double>& right, std::vector<double>& left);
	bool multipleAddTo(std::vector<double>& right, std::vector<double>& left);
	int nrows() {return row_sz;};
	int ncols() {return col_sz;};
	void print();
	bool removeRow(unsigned int row_id);
	bool removeRows(std::list<unsigned int>& row_ids);
	bool removeRows(std::list<unsigned int>::iterator start_row_ids, std::list<unsigned int>::iterator end_row_ids);
	bool removeColsFromRow(unsigned int row_id, std::list<unsigned int>& col_ids);
	//bool removeRows(std::list<unsigned int>& row_ids);
	void getRowSize(unsigned int rid, unsigned int &size, std::vector<unsigned int>& col_indices, std::vector<double>&values);
	void getRow_Size(unsigned int rid, unsigned int &size);
	void getColIndices_Value(unsigned int rid, unsigned int ptrSize, std::vector<unsigned int>&col_indices ,std::vector<double>&values);
	void CompressSparseRows(unsigned int total_threads, unsigned int tid, unsigned int st_rid, unsigned int end_rid, unsigned int &local_count, std::vector<unsigned int>&row_ptr, std::vector<unsigned int>&column_ind, std::vector<double>&values);
	void COO(unsigned int total_threads, unsigned int tid, unsigned int st_rid, unsigned int end_rid, unsigned int &local_count,std::vector<unsigned int>&row_ind, std::vector<unsigned int>&column_ind, std::vector<double>&values);

	void getDiagonal_vector(unsigned int total_threads, unsigned int tid, unsigned int st_rid, unsigned int end_rid,std::vector<double>&Diagonal_vect);
	unsigned int getNNZCount();
  unsigned int maxRowSize();
};
