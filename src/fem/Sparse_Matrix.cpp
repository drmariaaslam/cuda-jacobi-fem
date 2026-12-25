#include "Sparse_Matrix.h"


Sparse_Matrix::Sparse_Matrix(void)
{
	row_sz = 100;
	col_sz = 100;
}

Sparse_Matrix::Sparse_Matrix(unsigned int row_size, unsigned int col_size)
{
	row_sz = row_size;
	col_sz = col_size;
}

Sparse_Matrix::~Sparse_Matrix(void)
{
}

void Sparse_Matrix::setValue(unsigned int rid, unsigned int cid, double value)
{
	std::map<unsigned int, double>::iterator str = data_Matrix[rid].begin();
	std::map<unsigned int, double>::iterator end = data_Matrix[rid].end();
	str = data_Matrix[rid].find(cid);
	//while (str->first != cid && str != end) str++;
	if (str != end)
		if (value != 0)
			str->second = value;
		else
			data_Matrix[rid].erase(str);
	else
		if (value != 0)
			data_Matrix[rid][cid] = value;
}

void Sparse_Matrix::addValue(unsigned int rid, unsigned int cid, double value)
{
	if (value == 0) return;
	//#pragma omp critical
	//	{
	std::map<unsigned int, double>::iterator str = data_Matrix[rid].begin();
	std::map<unsigned int, double>::iterator end = data_Matrix[rid].end();
	str = data_Matrix[rid].find(cid);
	//while (str->first != cid && str != end) str++;
	if (str != end)
		str->second += value;
	else
		data_Matrix[rid][cid] = value;
	//}
}

double Sparse_Matrix::getValue(unsigned int rid, unsigned int cid)
{
	std::map<unsigned int, double>::iterator str = data_Matrix[rid].begin();
	std::map<unsigned int, double>::iterator end = data_Matrix[rid].end();
	str = data_Matrix[rid].find(cid);
	//while (str->first < cid && str != end) str++;
	if (str != end && str->first == cid)
		return str->second;
	else
		return 0;
}

bool Sparse_Matrix::multipleTo(std::vector<double>& right, std::vector<double>& left)
{
	if (right.size() < (unsigned int)this->col_sz)
	{
		std::cout << "Stiffness_Matrix::multipleTo right hand vector is too small.\n";
		return false;
	}
	if (left.size() < (unsigned int)this->row_sz) left.resize(this->row_sz);

	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_str = data_Matrix.begin();
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_end = data_Matrix.end();

	while (m_str != m_end)
	{
		double tmp = 0;
		std::map<unsigned int, double>::iterator r_str = m_str->second.begin();
		std::map<unsigned int, double>::iterator r_end = m_str->second.end();
		while (r_str != r_end)
		{
			double tmp1 = r_str->second * right[r_str->first];
			tmp += tmp1;
			r_str++;
		}
		left[m_str->first] = tmp;
		m_str++;
	}
	return true;
}

bool Sparse_Matrix::multipleTo(int st_rowid, int ed_rowid, std::vector<double>& right, std::vector<double>& left)
{
	if (right.size() < (unsigned int)this->col_sz)
	{
		std::cout << "Stiffness_Matrix::multipleAddTo right hand vector is too small.\n";
		return false;
	}
	if (left.size() < (unsigned int)this->row_sz)
	{
		std::cout << "stiffness_Matrix::multipleAddTo left hand vector is too small." << std::endl;
		return false;
	}

	if ((ed_rowid<st_rowid) || (st_rowid<0))
	{
		std::cout << "stiffness_Matrix::multipleAddTo invalid start or end rowids provided." << std::endl;
		return false;
	}

	if (ed_rowid>row_sz) ed_rowid = row_sz;

	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_str = data_Matrix.find(st_rowid);
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_end = data_Matrix.end();

	while ((m_str == m_end) && (st_rowid < ed_rowid))
	{
		st_rowid++;
		m_str = data_Matrix.find(st_rowid);
	}

	while ((m_str != m_end) && (st_rowid < ed_rowid))
	{
		double tmp = 0;
		std::map<unsigned int, double>::iterator r_str = m_str->second.begin();
		std::map<unsigned int, double>::iterator r_end = m_str->second.end();
		while (r_str != r_end)
		{
			tmp += r_str->second * right[r_str->first];
			r_str++;
		}
		left[m_str->first] = tmp;
		m_str++;
		if (m_str == m_end)  break;
		st_rowid = m_str->first;
	}
	return true;
}

bool Sparse_Matrix::multipleAddTo(std::vector<double>& right, std::vector<double>& left)
{
	if (right.size() < (unsigned int)this->col_sz)
	{
		std::cout << "Stiffness_Matrix::multipleAddTo right hand vector is too small.\n";
		return false;
	}
	if (left.size() < (unsigned int)this->row_sz)
	{
		std::cout << "stiffness_Matrix::multipleAddTo left hand vector is too small." << std::endl;
		return false;
	}


	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_str = data_Matrix.begin();
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_end = data_Matrix.end();

	while (m_str != m_end)
	{
		double tmp = 0;
		std::map<unsigned int, double>::iterator r_str = m_str->second.begin();
		std::map<unsigned int, double>::iterator r_end = m_str->second.end();
		while (r_str != r_end)
		{
			tmp += r_str->second * right[r_str->first];
			r_str++;
		}
		left[m_str->first] += tmp;
		m_str++;
	}
	return true;
}

bool Sparse_Matrix::addTo(Sparse_Matrix& mtr)
{
	if (this->col_sz != mtr.ncols() || this->row_sz != mtr.nrows())
	{
		std::cout << "Stiffness_Matrix::addTo both matrixs dimensions donot match." << std::endl;
		return false;
	}
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_str = data_Matrix.begin();
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_end = data_Matrix.end();

	/*while (m_str != m_end)
	  {
	  mtr.addRow(m_str->first, m_str->second);
	  m_str++;
	  }*/

	while (m_str != m_end)
	{
		std::map<unsigned int, double>::iterator r_str = m_str->second.begin();
		std::map<unsigned int, double>::iterator r_end = m_str->second.end();
		while (r_str != r_end)
		{
			mtr.addValue(m_str->first, r_str->first, r_str->second);
			r_str++;
		}
		m_str++;
	}
	return true;
}

bool Sparse_Matrix::subtractFrom(Sparse_Matrix& mtr)
{
	if (this->col_sz != mtr.ncols() || this->row_sz != mtr.nrows())
	{
		std::cout << "Stiffness_Matrix::addTo both matrixs dimensions donot match." << std::endl;
		return false;
	}
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_str = data_Matrix.begin();
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_end = data_Matrix.end();

	while (m_str != m_end)
	{
		std::map<unsigned int, double>::iterator r_str = m_str->second.begin();
		std::map<unsigned int, double>::iterator r_end = m_str->second.end();
		while (r_str != r_end)
		{
			mtr.addValue(m_str->first, r_str->first, r_str->second*-1);
			r_str++;
		}
		m_str++;
	}
	return true;

}

bool Sparse_Matrix::addRow(unsigned int rid, std::vector<double>& row)
{
	if (rid >= (unsigned int)this->row_sz)
	{
		std::cout << "Stiffness_Matrix::addRow row id is out of scope" << std::endl;
		return false;
	}
	if (row.size() < (unsigned int)row_sz)
	{
		std::cout << "Stiffness_Matrix:: provided row is of short size" << std::endl;
		return false;
	}

	for (unsigned int i = 0; i<(unsigned int)col_sz; i++)
		if (row[i] != 0)
			data_Matrix[rid][i] += row[i];
	return true;
}

bool Sparse_Matrix::addRow(unsigned int rid, std::map<unsigned int, double>& row)
{
	if (rid >= (unsigned int)this->row_sz)
	{
		std::cout << "Stiffness_Matrix::addRow row id is out of scope" << std::endl;
		return false;
	}

	std::map<unsigned int, double>::iterator start_row = row.begin();
	std::map<unsigned int, double>::iterator end_row = row.end();

	for (; start_row != end_row; start_row++)
		data_Matrix[rid][start_row->first] += start_row->second;
	return true;
}

void Sparse_Matrix::print()
{
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_str = data_Matrix.begin();
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_end = data_Matrix.end();

	while (m_str != m_end)
	{
		std::cout << "Row[" << m_str->first << "] -> {";
		std::map<unsigned int, double>::iterator r_str = m_str->second.begin();
		std::map<unsigned int, double>::iterator r_end = m_str->second.end();
		while (r_str != r_end)
		{
			std::cout << "<" << r_str->first << "," << r_str->second << ">,";
			r_str++;
		}
		m_str++;
		std::cout << "}\n";
	}
}

bool Sparse_Matrix::removeRow(unsigned int row_id)
{
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_str = data_Matrix.begin();
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_end = data_Matrix.end();

	m_str = data_Matrix.find(row_id);
	if (m_str != m_end)
		m_str->second.clear();
	return true;
}

bool Sparse_Matrix::removeRows(std::list<unsigned int>& row_ids)
{
	std::list<unsigned int>::iterator v_str = row_ids.begin();
	std::list<unsigned int>::iterator v_end = row_ids.end();
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_str = data_Matrix.begin();
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_end = data_Matrix.end();
	while ((v_str != v_end) && (m_str != m_end))
	{
		if (*v_str == m_str->first)
		{
			m_str->second.clear();
			v_str++; m_str++;
		}
		else if (*v_str < m_str->first) v_str++;
		else m_str++;
	}
	return true;
}

bool Sparse_Matrix::removeRows(std::list<unsigned int>::iterator str_itr, std::list<unsigned int>::iterator end_itr)
{
	while (str_itr != end_itr)
	{
		data_Matrix.erase(*str_itr);
		str_itr++;
	}
	return true;
}
// This function will remove elements from a rows which ids are provided as a list.
bool Sparse_Matrix::removeColsFromRow(unsigned int row_id, std::list<unsigned int>& col_ids)
{
	std::list<unsigned int>::iterator c_str;
	std::list<unsigned int>::iterator c_end = col_ids.end();
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_str = data_Matrix.find(row_id);
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_end = data_Matrix.end();
	if (m_str != m_end)
	{
		for (c_str = col_ids.begin(); c_str != c_end; c_str++)
			m_str->second.erase(*c_str);
		//std::cout << "col:" << *c_str <<std::endl;
	}
	return true;
}

void Sparse_Matrix::getRowSize(unsigned int rid, unsigned int &ptrSize, std::vector<unsigned int>&col_indices ,std::vector<double>&values)
{
	//std::cout << std::endl<<"rid:" << rid << std::endl;
	ptrSize=data_Matrix[rid].size();
	std::map<unsigned int, double>::iterator str = data_Matrix[rid].begin();
	std::map<unsigned int, double>::iterator end = data_Matrix[rid].end();
	//std::cout << "cid(";
	while (str != end)
	{
		col_indices.push_back(str->first);
		values.push_back(str->second);
		//std::cout << str->first << ",  ";
		str++;

	}
	//std::cout << ")" << std::endl;
	//std::cout << "row [:" <<rid<<"] size:"<< ptrSize <<std::endl;
}
void Sparse_Matrix::getRow_Size(unsigned int rid, unsigned int &ptrSize)
{
	unsigned int ptr = 0;
	ptr = data_Matrix[rid].size();
	ptrSize = ptr;
}
void Sparse_Matrix::getColIndices_Value(unsigned int rid, unsigned int ptrSize, std::vector<unsigned int>&col_indices ,std::vector<double>&values)
{
	std::map<unsigned int, double>::iterator str = data_Matrix[rid].begin();
	std::map<unsigned int, double>::iterator end = data_Matrix[rid].end();
	while (str != end)
	{
		col_indices[ptrSize] = str->first;
		values[ptrSize] = str->second;
		ptrSize++; str++;

	}
}
void Sparse_Matrix ::CompressSparseRows(unsigned int total_threads,unsigned int tid,unsigned int st_rid,unsigned int end_rid,unsigned int &local_count,std::vector<unsigned int>&row_ptr,std::vector<unsigned int>&column_ind,std::vector<double>&values)
{

#pragma omp single
	{
		global_count.resize(total_threads + 2);
		global_count[0] = 0;
		row_ptr[0]=0;
	}
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_str = data_Matrix.find(st_rid);
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_end = data_Matrix.find(end_rid);

	unsigned int size = 0,id=0,index=0;
	local_count = 0;
	while (m_str != m_end)
	{
		size = m_str->second.size();
		local_count += size;
		m_str++;
	}

	global_count[tid+1]= local_count;
#pragma omp barrier
#pragma omp single
	{
		for (int i = 0; i <= total_threads; i++)
			global_count[i + 1]+= global_count[i];
		column_ind.resize(global_count[total_threads]);
		values.resize(global_count[total_threads ]);
	}
	m_str = data_Matrix.find(st_rid);

	row_ptr[m_str->first]= global_count[tid];
	index = global_count[tid];
	while (m_str != m_end)
	{
		id = m_str->first;
		size = m_str->second.size();
		row_ptr[id + 1] = size + row_ptr[id];
		std::map<unsigned int, double>::iterator r_str = m_str->second.begin();
		std::map<unsigned int, double>::iterator r_end = m_str->second.end();
		while (r_str != r_end)
		{
			column_ind[index] = r_str->first;
			values[index] = r_str->second;
			r_str++;
			index++;
		}
		m_str++;
	}
}
void Sparse_Matrix ::COO(unsigned int total_threads,unsigned int tid,unsigned int st_rid,unsigned int end_rid,unsigned int &local_count,std::vector<unsigned int>&row_ind,std::vector<unsigned int>&column_ind,std::vector<double>&values)
{
#pragma omp single
	{
		global_count.resize(total_threads + 2);
		global_count[0] = 0;
	}
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_str = data_Matrix.find(st_rid);
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_end = data_Matrix.find(end_rid);

	unsigned int size = 0,id=0,index=0;
	local_count = 0;
	while (m_str != m_end)
	{
		size = m_str->second.size();
		local_count += size;
		m_str++;
	}

	global_count[tid+1]= local_count;
#pragma omp barrier
#pragma omp single
	{
		for (int i = 0; i <= total_threads; i++)
			global_count[i + 1]+= global_count[i];
		row_ind.resize(global_count[total_threads]);
		column_ind.resize(global_count[total_threads]);
		values.resize(global_count[total_threads ]);
	}
	m_str = data_Matrix.find(st_rid);
	index = global_count[tid];
	while (m_str != m_end)
	{
		id = m_str->first;
		size = m_str->second.size();
		std::map<unsigned int, double>::iterator r_str = m_str->second.begin();
		std::map<unsigned int, double>::iterator r_end = m_str->second.end();
		while (r_str != r_end)
		{
			row_ind[index]=m_str->first;
			column_ind[index] = r_str->first;
			values[index] = r_str->second;
			r_str++;
			index++;
		}
		m_str++;
	}


}
void Sparse_Matrix::getDiagonal_vector(unsigned int total_threads, unsigned int tid, unsigned int st_rid, unsigned int end_rid,std::vector<double>&Diagonal_vect)
{
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_str = data_Matrix.find(st_rid);
	std::map<unsigned int, std::map<unsigned int, double> >::iterator m_end = data_Matrix.find(end_rid);
	while (m_str != m_end)
	{
		std::map<unsigned int, double>::iterator r_str = m_str->second.begin();
		std::map<unsigned int, double>::iterator r_end = m_str->second.end();
		while (r_str != r_end)
		{
			if (r_str->first == m_str->first)
				Diagonal_vect[m_str->first] =1/ r_str->second;
			r_str++;
		}
		m_str++;
	}

}
/*
   Stiffness_Matrix::getNNZCount()
   @Remarks: It will return total number of enteries in matrix.
   */
unsigned int Sparse_Matrix::getNNZCount()
{
	unsigned int dat_count = 0;
	std::map< unsigned int, std::map<unsigned int, double> >::iterator  mtr_itr1 = data_Matrix.begin();
	std::map< unsigned int, std::map<unsigned int, double> >::iterator  mtr_itr2 = data_Matrix.end();
	for (;mtr_itr1 != mtr_itr2; mtr_itr1++)
		dat_count += mtr_itr1->second.size();
	return dat_count;
}

unsigned int Sparse_Matrix::maxRowSize()
{
	unsigned int rowsz = 0;
	std::map< unsigned int, std::map<unsigned int, double> >::iterator  mtr_itr1 = data_Matrix.begin();
	std::map< unsigned int, std::map<unsigned int, double> >::iterator  mtr_itr2 = data_Matrix.end();
	for (; mtr_itr1 != mtr_itr2; mtr_itr1++)
	{
		unsigned int tmp = mtr_itr1->second.size();
		if (tmp > rowsz) rowsz = tmp;
	}
	return rowsz;
}
